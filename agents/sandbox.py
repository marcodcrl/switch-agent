"""Sandboxed execution of LLM-generated pandas code.

Generated code runs in a *separate subprocess*, not via a bare exec() in
this process, with a hard timeout and a restricted set of builtins. That
means a bad generation (infinite loop, `import os`, trying to open files)
can't hang this process or touch anything outside the subprocess, and gets
killed at the timeout instead of running forever.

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
import builtins
import json
import sys

import numpy as np
import pandas as pd

_ALLOWED_BUILTIN_NAMES = (
    "len", "range", "enumerate", "zip", "map", "filter", "sorted",
    "sum", "min", "max", "abs", "round", "list", "dict", "set",
    "tuple", "str", "int", "float", "bool", "print", "isinstance",
    "Exception", "ValueError", "TypeError", "KeyError",
)
_SAFE_BUILTINS = {
    name: getattr(builtins, name) for name in _ALLOWED_BUILTIN_NAMES if hasattr(builtins, name)
}

df = pd.read_csv(__CSV_PATH__)

_globals = {"__builtins__": _SAFE_BUILTINS, "pd": pd, "np": np, "df": df}
_locals = {}

result = None
try:
    exec(compile(__CODE__, "<generated_code>", "exec"), _globals, _locals)
    result = _locals.get("result", _globals.get("result"))
except Exception as e:
    print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}))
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


try:
    payload = json.dumps({"ok": True, "result": _jsonable(result)})
except TypeError:
    payload = json.dumps({"ok": True, "result": str(result)})

print(payload)
'''


@dataclass
class ExecResult:
    ok: bool
    result: Any = None
    error: Optional[str] = None
    timed_out: bool = False


def run_code(code: str, csv_path: str, timeout: int = 10) -> ExecResult:
    """Execute one generated pandas snippet against the CSV at csv_path.

    The snippet runs with `df`, `pd`, and `np` already in scope and is
    expected to assign its answer to a variable named `result`. Anything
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
        return ExecResult(ok=True, result=payload.get("result"))
    return ExecResult(ok=False, error=payload.get("error", "Unknown error"))
