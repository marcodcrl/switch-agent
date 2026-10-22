"""PandasAgent: answers dataset questions by writing pandas code and
running it, retrying (with the error fed back into the next prompt) up to
MAX_CODE_RETRIES times if execution fails.
"""
import ast
import os
import re
from typing import Any, Dict, List, Optional

import pandas as pd

from agents.prompts import build_pandas_messages
from agents.sandbox import run_code
from core.config import (
    CODE_EXEC_TIMEOUT,
    DATASETS_DIR,
    MAX_CODE_RETRIES,
    SCHEMA_CELL_CHARS,
    SCHEMA_SAMPLE_VALUES,
)

_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)
# A reply cut off at max_tokens can open a fence and never close it.
_OPEN_FENCE_RE = re.compile(r"```(?:python)?\s*(.*)", re.DOTALL)

NO_CODE_ERROR = "The model replied without any runnable python code."


def _parses(code: str) -> bool:
    try:
        ast.parse(code)
    except (SyntaxError, ValueError):
        return False
    return True


def _salvage(text: str) -> str:
    """Longest leading run of lines that parses and mentions `result`.

    Covers the common small-model shape of valid code followed by a sentence
    of commentary. The `result` requirement stops a stray prose line that
    happens to be valid python (`result = 10` is code; "The dataset contains
    1000 rows." is not) from being mistaken for an answer.
    """
    lines = text.splitlines()
    for end in range(len(lines), 0, -1):
        chunk = "\n".join(lines[:end]).strip()
        if chunk and "result" in chunk and _parses(chunk):
            return chunk
    return ""


def _extract_code(raw: str) -> str:
    """Pull runnable python out of the reply, or return "" if there is none.

    Returning "" matters. The previous fallback handed the model's prose
    straight to the sandbox, so "the model answered in English instead of
    writing code" was reported as a SyntaxError and read like a code bug --
    which is exactly how a whole eval run of prose answers came back labelled
    `error` with no indication that no code had ever been generated.
    """
    text = raw or ""
    match = _CODE_BLOCK_RE.search(text)
    if match:
        candidate = match.group(1)
    else:
        open_match = _OPEN_FENCE_RE.search(text)
        candidate = open_match.group(1) if open_match else text
    candidate = candidate.strip()
    if not candidate:
        return ""
    if _parses(candidate):
        return candidate
    return _salvage(candidate)


def _example_values(series: pd.Series, limit: int, cell_chars: int) -> str:
    values = []
    for value in series.dropna().unique()[:limit]:
        text = " ".join(str(value).split())
        if len(text) > cell_chars:
            text = text[: cell_chars - 1] + "\u2026"
        values.append(f'"{text}"')
    return ", ".join(values)


def _schema_summary(
    df: pd.DataFrame,
    max_values: int = SCHEMA_SAMPLE_VALUES,
    cell_chars: int = SCHEMA_CELL_CHARS,
) -> str:
    """One line per column: exact name, dtype, and a few example values.

    Deliberately not `df.head(n).to_string()`. That pads every cell to the
    width of the widest column, and on a 37-column survey it produced 8.3k
    characters -- most of it whitespace -- which does not fit in a 2k-token
    context alongside the question. Distinct values also say more about a
    categorical survey column than the first three rows do.

    The row and column counts are deliberately NOT included: "how many rows
    does the dataset have" is a benchmark question, and putting the answer in
    the prompt would let the model hardcode it instead of computing it.
    """
    lines = []
    for col in df.columns:
        examples = _example_values(df[col], max_values, cell_chars)
        suffix = f" e.g. {examples}" if examples else ""
        # The name is quoted because several survey columns carry a trailing
        # space, which is invisible unquoted and produces a KeyError when the
        # model retypes the name without it.
        lines.append(f'- "{col}" ({df[col].dtype}){suffix}')
    return "\n".join(lines)


def _format_result(value: Any) -> str:
    if isinstance(value, dict) and value.get("__type__") in ("dataframe", "series"):
        return str(value["data"])
    return str(value)


class PandasAgent:
    """Answers natural-language questions over a fixed CSV dataset by
    generating pandas code and executing it in a sandboxed subprocess
    (see agents.sandbox)."""

    def __init__(
        self,
        llm,
        datasets_dir: str = DATASETS_DIR,
        max_retries: int = MAX_CODE_RETRIES,
        timeout: int = CODE_EXEC_TIMEOUT,
    ):
        self.llm = llm
        self.datasets_dir = datasets_dir
        self.max_retries = max_retries
        self.timeout = timeout
        self._schemas: Dict[str, str] = {}
        self._columns: Dict[str, List[str]] = {}

    def list_datasets(self) -> List[str]:
        if not os.path.isdir(self.datasets_dir):
            return []
        return sorted(f for f in os.listdir(self.datasets_dir) if f.lower().endswith(".csv"))

    def _default_dataset(self) -> Optional[str]:
        datasets = self.list_datasets()
        return datasets[0] if datasets else None

    def _schema_for(self, filename: str) -> str:
        if filename not in self._schemas:
            path = os.path.join(self.datasets_dir, filename)
            df = pd.read_csv(path, nrows=200)
            self._schemas[filename] = _schema_summary(df)
            self._columns[filename] = [str(c) for c in df.columns]
        return self._schemas[filename]

    def dataset_summary(self) -> str:
        """One-line-per-file summary, used by the planner's router prompt
        so it knows what the pandas tool can actually answer."""
        datasets = self.list_datasets()
        if not datasets:
            return "(no datasets available)"
        parts = []
        for name in datasets:
            self._schema_for(name)  # populates self._columns as a side effect
            cols = self._columns[name]
            shown = ", ".join(cols[:6])
            more = f", +{len(cols) - 6} more" if len(cols) > 6 else ""
            parts.append(f"{name}: {len(cols)} columns ({shown}{more})")
        return "; ".join(parts)

    def all_columns(self) -> List[str]:
        """Lowercased column names across every known dataset. Used for a
        cheap, deterministic routing hint (see PlannerAgent._route) -- if a
        question names an actual column verbatim, that's a much more
        reliable signal than asking a 1B-parameter model to classify intent."""
        for name in self.list_datasets():
            self._schema_for(name)  # populates self._columns as a side effect
        cols = set()
        for col_list in self._columns.values():
            cols.update(c.lower() for c in col_list)
        return sorted(cols)

    def answer(self, question: str, dataset_name: Optional[str] = None) -> Dict[str, Any]:
        """Generate + execute pandas code for `question`, retrying on
        failure. Always returns a dict with at least {"answer", "success"}.

        `steps` on the returned dict holds one entry per attempt, each with
        the exact `input` (the messages sent to the LLM, including any
        retry/error note) and `output` (raw LLM text, extracted code,
        whether it ran, and its result/error) -- so every retry is fully
        inspectable, not just the final one.
        """
        dataset_name = dataset_name or self._default_dataset()
        if dataset_name is None:
            return {"answer": "No dataset is available to query.", "success": False, "steps": []}

        csv_path = os.path.join(self.datasets_dir, dataset_name)
        schema = self._schema_for(dataset_name)

        steps: List[Dict[str, Any]] = []
        for attempt_num in range(1, self.max_retries + 1):
            failed_so_far = [
                {"code": s["output"]["extracted_code"], "error": s["output"]["error"]}
                for s in steps
                if not s["output"]["success"]
            ]
            messages = build_pandas_messages(question, schema, failed_attempts=failed_so_far)
            raw = self.llm.generate(messages=messages, max_new_tokens=300)
            code = _extract_code(raw)

            if not code:
                steps.append({
                    "attempt": attempt_num,
                    "input": {"messages": messages},
                    "output": {
                        "raw_llm_output": raw,
                        "extracted_code": "",
                        "success": False,
                        "result": None,
                        "printed": "",
                        "error": NO_CODE_ERROR  + "reply:" + raw,
                    },
                })
                continue

            exec_result = run_code(code, csv_path, timeout=self.timeout)
            steps.append({
                "attempt": attempt_num,
                "input": {"messages": messages},
                "output": {
                    "raw_llm_output": raw,
                    "extracted_code": code,
                    "success": exec_result.ok,
                    "result": exec_result.result if exec_result.ok else None,
                    "printed": exec_result.printed if exec_result.ok else "",
                    "error": exec_result.error if not exec_result.ok else None,
                },
            })

            if exec_result.ok:
                return {
                    "answer": _format_result(exec_result.result),
                    "success": True,
                    "code": code,
                    "result": exec_result.result,
                    # What the snippet printed, or the printed form of
                    # `result` as rendered inside the sandbox. `answer` is the
                    # user-facing string; `output` is the verbatim one, which
                    # is what an automated grader should compare.
                    "output": exec_result.printed,
                    "stdout": exec_result.stdout,
                    "dataset": dataset_name,
                    "steps": steps,
                }

        last_output = steps[-1]["output"]
        return {
            "answer": f"I couldn't compute an answer after {self.max_retries} attempts. Last error: {last_output['error']}",
            "success": False,
            "code": last_output["extracted_code"],
            "error": last_output["error"],
            "output": "",
            "dataset": dataset_name,
            "steps": steps,
        }
