"""Tests for app/api.py, with the LLM and the RAG stack stubbed out.

Importing app.api normally loads a GGUF model and the whole retrieval stack
(Qdrant, sentence-transformers, MLflow). None of that is needed to check that
the pandas endpoints honour their contract, so both are replaced with stubs
before the import. Everything else -- the dataset registry, PandasAgent's
generate/execute/retry loop, the real sandbox subprocess -- is the actual code.

    python -m unittest discover tests
"""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# --- stubs, installed before app.api is imported ---------------------------

_llama = types.ModuleType("llama_cpp")
_llama.Llama = object
sys.modules.setdefault("llama_cpp", _llama)


class StubLLM:
    """Returns whatever `StubLLM.reply` is set to, as the model would."""

    reply = "```python\nresult = len(df)\n```"

    def __init__(self, *args, **kwargs):
        self.calls = []

    def generate(self, messages, max_new_tokens=150):
        self.calls.append(messages)
        return StubLLM.reply


_loader = types.ModuleType("llm.loader")
_loader.LocalLLM = StubLLM
sys.modules["llm.loader"] = _loader


class StubRAGAgent:
    def __init__(self, *args, **kwargs):
        self.enricher = None

    def answer(self, *args, **kwargs):
        return {"answer": "", "sources": []}


_rag = types.ModuleType("rag.agent")
_rag.EnhancedRAGAgent = StubRAGAgent
sys.modules["rag.agent"] = _rag

from fastapi.testclient import TestClient  # noqa: E402

import app.api as api  # noqa: E402

client = TestClient(api.app)

SAMPLE_CSV = ROOT / "data" / "datasets" / "unified_surveys.csv"


def set_reply(code: str):
    StubLLM.reply = f"```python\n{code}\n```"


class TestMeta(unittest.TestCase):
    def test_health_keeps_its_original_shape(self):
        body = client.get("/health").json()
        self.assertEqual(body["status"], "healthy")
        self.assertIn("ml_enricher_available", body)   # pre-existing key
        self.assertIn("model", body)                   # added for evaluators
        self.assertIn("datasets", body)

    def test_datasets_lists_the_repo_dataset(self):
        body = client.get("/datasets").json()
        names = [d["name"] for d in body["datasets"]]
        self.assertIn("unified_surveys.csv", names)

    def test_register_by_path_and_unregister(self):
        body = client.post("/datasets", json={"name": "bench",
                                              "path": str(SAMPLE_CSV)}).json()
        self.assertTrue(body["ok"])
        self.assertGreater(body["dataset"]["rows"], 0)
        self.assertTrue(client.delete("/datasets/bench").json()["ok"])

    def test_register_inline_csv(self):
        body = client.post("/datasets", json={"name": "inline",
                                              "csv": "a,b\n1,2\n3,4\n"}).json()
        self.assertEqual((body["dataset"]["rows"], body["dataset"]["columns"]), (2, 2))
        client.delete("/datasets/inline")

    def test_registering_does_not_touch_the_planner(self):
        # A registered dataset must not change what /ask's router believes it
        # can answer, or the two endpoints would drift apart.
        before = api.pandas_agent.dataset_summary()
        client.post("/datasets", json={"name": "tmp", "csv": "x\n1\n"})
        self.assertEqual(api.pandas_agent.dataset_summary(), before)
        client.delete("/datasets/tmp")

    def test_unknown_dataset_is_a_400(self):
        r = client.post("/agents/pandas/solve",
                        json={"question": "rows?", "dataset": "nope"})
        self.assertEqual(r.status_code, 400)


class TestPandasSolve(unittest.TestCase):
    def setUp(self):
        api._pandas_agents.clear()
        client.post("/datasets", json={"name": "inline",
                                       "csv": "a,b\n1,2\n3,4\n5,6\n"})

    def tearDown(self):
        client.delete("/datasets/inline")
        StubLLM.reply = "```python\nresult = len(df)\n```"

    def test_result_variable_is_returned_as_printed_output(self):
        set_reply("result = len(df)")
        body = client.post("/agents/pandas/solve", json={
            "question": "How many rows?", "task_id": "T001", "dataset": "inline",
        }).json()

        self.assertTrue(body["ok"])
        self.assertEqual(body["task_id"], "T001")
        self.assertEqual(body["code"], "result = len(df)")
        self.assertEqual(body["output"], "3")
        self.assertEqual(body["attempts"], 1)
        self.assertIsNone(body["error"])
        for field in ("ok", "output", "answer", "code", "attempts", "model",
                      "elapsed_ms", "error", "dataset", "dataset_path"):
            self.assertIn(field, body, f"missing contract field: {field}")

    def test_printed_output_is_captured_too(self):
        # The prompt asks for `result`, but models print anyway. Both work,
        # and a print wins because it is the more literal answer.
        set_reply("print(df['a'].sum())")
        body = client.post("/agents/pandas/solve",
                           json={"question": "sum of a?", "dataset": "inline"}).json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["output"], "9")

    def test_dataframe_output_is_rendered_as_pandas_prints_it(self):
        set_reply("result = df.head(2)")
        body = client.post("/agents/pandas/solve",
                           json={"question": "first rows?", "dataset": "inline"}).json()
        self.assertTrue(body["ok"])
        # Not a records dict -- the real printed table, with its header row.
        self.assertIn("a  b", body["output"])
        self.assertNotIn("__type__", body["output"])

    def test_failing_code_reports_instead_of_raising(self):
        set_reply("result = df.no_such_column.sum()")
        body = client.post("/agents/pandas/solve", json={
            "question": "impossible", "dataset": "inline",
            "max_attempts": 2, "include_attempts": True,
        }).json()

        self.assertFalse(body["ok"])
        self.assertEqual(body["attempts"], 2)
        self.assertIn("AttributeError", body["error"])
        self.assertEqual(len(body["attempts_log"]), 2)
        self.assertIsNotNone(body["code"])

    def test_batch_applies_its_defaults(self):
        set_reply("result = len(df)")
        body = client.post("/agents/pandas/batch", json={
            "questions": [{"question": "rows?", "task_id": "T001"},
                          {"question": "rows again?", "task_id": "T002"}],
            "dataset": "inline", "max_attempts": 2,
        }).json()
        self.assertEqual(body["count"], 2)
        self.assertTrue(body["ok"])
        self.assertEqual([r["task_id"] for r in body["results"]], ["T001", "T002"])


class TestSandboxFixes(unittest.TestCase):
    """The three sandbox gaps the benchmark surfaced."""

    def _run(self, code):
        from agents.sandbox import run_code
        return run_code(code, str(SAMPLE_CSV), timeout=30)

    def test_comprehension_sees_names_the_snippet_defined(self):
        r = self._run("scores = {'a': 1}\nresult = {k: scores[k] for k in ['a']}")
        self.assertTrue(r.ok, r.error)
        self.assertEqual(r.printed, "{'a': 1}")

    def test_ast_is_available_for_stringified_lists(self):
        r = self._run("result = ast.literal_eval(\"['Never']\")[0]")
        self.assertTrue(r.ok, r.error)
        self.assertEqual(r.printed, "Never")

    def test_lazy_imports_inside_pandas_still_work(self):
        r = self._run("result = pd.Timestamp('2025-01-02').strftime('%Y-%m-%d')")
        self.assertTrue(r.ok, r.error)
        self.assertEqual(r.printed, "2025-01-02")

    def test_dangerous_imports_are_still_blocked(self):
        r = self._run("import os\nresult = os.listdir('/')")
        self.assertFalse(r.ok)
        self.assertIn("not allowed", r.error)

    def test_timeout_still_bites(self):
        r = self._run("while True:\n    pass")
        self.assertFalse(r.ok)
        self.assertTrue(r.timed_out)


if __name__ == "__main__":
    unittest.main()
