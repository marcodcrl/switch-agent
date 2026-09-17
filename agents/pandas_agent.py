"""PandasAgent: answers dataset questions by writing pandas code and
running it, retrying (with the error fed back into the next prompt) up to
MAX_CODE_RETRIES times if execution fails.
"""
import os
import re
import ast
from typing import Any, Dict, List, Optional

import pandas as pd

from agents.prompts import build_pandas_messages
from agents.sandbox import run_code
from core.config import CODE_EXEC_TIMEOUT, DATASETS_DIR, MAX_CODE_RETRIES

_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)


def _extract_code(raw: str) -> str:
    """Pull the code out of a ```python ... ``` block; fall back to the raw
    text if the model didn't fence it (small models sometimes skip this)."""
    match = _CODE_BLOCK_RE.search(raw)
    return (match.group(1) if match else raw).strip()


def safe_eval(val):
    try:
        return ast.literal_eval(val)
    except:
        return val

def _schema_summary(df: pd.DataFrame, n_samples: int = 3) -> str:
    cols = df.columns
    sample = df.head(n_samples).to_string(index=False)
    exclude = [
    "Unnamed: 0","lastUpdateDate","In what country do you live?","Where do you live?","Original_Language",
    ]
    print("Columns: ", cols)
    
    options = {
    col: (
        df[col]
        .dropna()
        .apply(safe_eval)
        .explode()
        .unique()
        .tolist()
    )
    for col in cols if col not in exclude
    }
    return f"Columns: {cols}" # \n\nSample rows:\n{sample}\n\nUnique options: {options}"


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
        return "; ".join(f"{name}: {self._schema_for(name).splitlines()[0]}" for name in datasets)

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
