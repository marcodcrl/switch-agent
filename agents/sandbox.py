"""Sandboxed execution of LLM-generated pandas code.

Generated code runs in a *separate subprocess*, not via a bare exec() in
this process, with a hard timeout and a restricted set of builtins. That
means a bad generation (infinite loop, `import os`, trying to open files)
can't hang this process or touch anything outside the subprocess, and gets
killed at the timeout instead of running forever. Imports go through an
allow-list (see _ALLOWED_IMPORT_ROOTS in the runner template).

This is "limit the blast radius" sandboxing, not a hardened security
boundary -- it still runs as the same OS user. Don't point it at sensitive
data and don't expose it to untrusted/internet callers.
"""
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Any, Optional

# Plain string template (not str.format()) so the generated code's own
# braces/quotes never collide with template syntax -- the two placeholders
# below are swapped out with repr() (i.e. safe Python literals) via replace().
_RUNNER_TEMPLATE = '''\
import ast
import builtins
import contextlib
import io
import json
import sys

import numpy as np
import pandas as pd

_ALLOWED_BUILTIN_NAMES = (
    "len", "range", "enumerate", "zip", "map", "filter", "sorted",
    "sum", "min", "max", "abs", "round", "list", "dict", "set",
    "tuple", "str", "int", "float", "bool", "print", "isinstance",
    "any", "all", "reversed", "repr", "divmod", "type",
    "Exception", "ValueError", "TypeError", "KeyError",
)
_SAFE_BUILTINS = {
    name: getattr(builtins, name) for name in _ALLOWED_BUILTIN_NAMES if hasattr(builtins, name)
}

# Removing __import__ outright also breaks pandas/numpy themselves: several of
# their operations import lazily from inside the calling frame (Timestamp
# .strftime pulls in _strptime/locale, for example) and those raise
# KeyError: '__import__' instead of doing anything dangerous. So __import__ is
# present but allow-listed: the stdlib and data modules pandas actually reaches
# for, and nothing that touches the filesystem, the network or the process.
_ALLOWED_IMPORT_ROOTS = {
    "pandas", "numpy", "dateutil", "pytz", "zoneinfo", "six",
    "datetime", "_datetime", "_strptime", "time", "calendar",
    "locale", "_locale", "encodings", "codecs",
    "math", "cmath", "statistics", "decimal", "fractions", "random",
    "itertools", "functools", "operator", "collections", "heapq", "bisect",
    "re", "json", "ast", "copy", "warnings", "typing", "textwrap",
    "string", "unicodedata", "struct", "array", "enum", "numbers",
}
_real_import = builtins.__import__


def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if root not in _ALLOWED_IMPORT_ROOTS:
        raise ImportError(f"import of {name!r} is not allowed in the sandbox")
    return _real_import(name, globals, locals, fromlist, level)


_SAFE_BUILTINS["__import__"] = _guarded_import

df = pd.read_csv(__CSV_PATH__)

# ONE namespace, deliberately -- not separate globals/locals dicts. With two,
# a comprehension body cannot see names the snippet itself defined: the
# comprehension gets its own function scope whose free variables resolve
# against globals, so `scores = {...}` followed by `{k: scores[k] for k in ...}`
# raised NameError. Generated code hits that shape constantly.
_ns = {"__builtins__": _SAFE_BUILTINS, "pd": pd, "np": np, "ast": ast, "df": df}

# Anything the snippet prints is captured separately, so it never collides
# with the JSON envelope this runner writes to the real stdout below.
_printed = io.StringIO()

result = None
try:
    with contextlib.redirect_stdout(_printed):
        exec(compile(__CODE__, "<generated_code>", "exec"), _ns)
    result = _ns.get("result")
except Exception as e:
    print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}", "stdout": _printed.getvalue()}))
    sys.exit(0)


def _jsonable(value):
    if isinstance(value, pd.DataFrame):
        return {
            "__type__": "dataframe",
            "data": value.head(50).to_dict(orient="records"),
            "shape": list(value.shape),
        }
    if isinstance(value, pd.Series):
        return {"__type__": "series", "data": value.head(50).to_dict()}
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()[:50]
    return value


def _printed_form(value):
    """What `print(value)` would show.

    Computed HERE, inside the sandbox, while `value` is still a real
    DataFrame/Series -- once it has been through _jsonable() the index name,
    dtype line and row order are gone and the rendering can only be guessed
    at. Callers that need to compare against pandas' own printed output (the
    benchmark does) want this, not a reconstruction.
    """
    if value is None:
        return ""
    try:
        return str(value)
    except Exception as e:
        return f"<unprintable {type(value).__name__}: {e}>"


_envelope = {
    "ok": True,
    "result": _jsonable(result),
    "result_text": _printed_form(result),
    "stdout": _printed.getvalue(),
}
try:
    payload = json.dumps(_envelope)
except TypeError:
    _envelope["result"] = str(result)
    payload = json.dumps(_envelope)

print(payload)
'''


@dataclass
class ExecResult:
    ok: bool
    result: Any = None
    error: Optional[str] = None
    timed_out: bool = False
    # `result_text` is str(result) as computed inside the sandbox -- i.e.
    # exactly what print(result) would have shown, before _jsonable() flattened
    # a DataFrame/Series into records. `stdout` is whatever the snippet itself
    # printed. Both are "" when there is nothing to show.
    result_text: str = ""
    stdout: str = ""

    @property
    def printed(self) -> str:
        """The snippet's own output if it printed, else the printed form of
        `result`. This is the string to compare against an expected answer."""
        return (self.stdout or "").strip() or (self.result_text or "").strip()


def run_code(code: str, csv_path: str, timeout: int = 10) -> ExecResult:
    """Execute one generated pandas snippet against the CSV at csv_path.

    The snippet runs with `df`, `pd`, `np` and `ast` already in scope and is
    expected to assign its answer to a variable named `result`. Whatever it
    prints is captured too (see ExecResult.printed). Imports are allow-listed
    to safe stdlib/data modules; anything else raises ImportError. Anything
    requiring `import` will fail (no `__import__` in the restricted
    builtins) -- the snippet shouldn't need anything beyond pandas/numpy.
    """
    script = (
        _RUNNER_TEMPLATE
        .replace("__CSV_PATH__", repr(csv_path))
        .replace("__CODE__", repr(code))
    )

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(script)
        script_path = f.name

    try:
        proc = subprocess.run(
            [sys.executable, script_path],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return ExecResult(ok=False, error=f"Code timed out after {timeout}s", timed_out=True)
    finally:
        os.remove(script_path)

    if proc.returncode != 0:
        # Crashed before it could print clean JSON (e.g. a SyntaxError in
        # the generated snippet, caught by compile() before exec() even runs
        # -- those surface as a traceback on stderr, not our JSON envelope).
        return ExecResult(ok=False, error=(proc.stderr.strip()[-2000:] or "Unknown execution failure"))

    stdout = proc.stdout.strip()
    last_line = stdout.splitlines()[-1] if stdout else ""
    try:
        payload = json.loads(last_line)
    except (json.JSONDecodeError, IndexError):
        return ExecResult(ok=False, error=f"Could not parse sandbox output: {stdout[:500]!r}")

    if payload.get("ok"):
        return ExecResult(
            ok=True,
            result=payload.get("result"),
            result_text=payload.get("result_text", "") or "",
            stdout=payload.get("stdout", "") or "",
        )
    return ExecResult(
        ok=False,
        error=payload.get("error", "Unknown error"),
        stdout=payload.get("stdout", "") or "",
    )
