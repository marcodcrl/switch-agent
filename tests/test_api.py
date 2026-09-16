"""Tests for app/api.py, with the model and the retrieval backends stubbed.

Importing app.api normally loads a GGUF model, an on-disk Qdrant store,
sentence-transformers and MLflow. None of that is needed to check that the
endpoints honour their contracts, so the stubs go in before the import:

    llama_cpp / llm.loader   -> a model that returns a canned reply
    rag.retriever            -> a fixed, pre-scored corpus
    rag.personalization      -> a no-op MLInterface

Everything else is the real code: the dataset registry, PandasAgent's
generate/execute/retry loop, the actual sandbox subprocess, and the real
EnhancedRAGAgent (only its retriever is fake).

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


# --- a fake corpus, already reranked, with known scores -------------------
# Scores descend past the configured threshold (0.0) so the tests can tell
# "the threshold removed this" apart from "retrieval found nothing".
_SCORES = [5.0, 4.0, 3.0, 2.0, 1.0, -1.0, -2.0, -3.0]


class FakeDoc:
    def __init__(self, content, metadata):
        self.page_content = content
        self.metadata = dict(metadata)


CORPUS = [
    FakeDoc(
        f"Chunk {i} about sustainable diets and carbon footprint.",
        {
            "id": f"uuid-{i}",
            "source": f"/kb/paper{(i % 3) + 1}.pdf",
            "page": i,
            "title": f"Paper {(i % 3) + 1}",
            "relevance_score": score,
        },
    )
    for i, score in enumerate(_SCORES)
]


class FakeCompressor:
    """Stands in for ScoringCrossEncoderReranker -- only `top_n` matters."""

    def __init__(self, top_n):
        self.top_n = top_n


class FakeRetriever:
    """Stands in for the ContextualCompressionRetriever."""

    def __init__(self, top_n=5):
        self.base_compressor = FakeCompressor(top_n)


def fake_retrieve_context(retriever, query, k=5, threshold=0.0):
    """Mirrors the real one: rerank cut-off, then threshold, then k."""
    top_n = getattr(getattr(retriever, "base_compressor", None), "top_n", 5)
    docs = [FakeDoc(d.page_content, d.metadata) for d in CORPUS[:top_n]]
    if threshold is not None:
        docs = [d for d in docs
                if d.metadata.get("relevance_score", float("-inf")) >= threshold]
    return docs[:k]


_retriever_mod = types.ModuleType("rag.retriever")
_retriever_mod.retrieve_context = fake_retrieve_context
_retriever_mod.load_vectorstore = lambda: FakeRetriever()
_retriever_mod.get_corpus_size = lambda *a, **k: len(CORPUS)
_retriever_mod.format_sources = lambda docs: [
    {"content": d.page_content, "source": d.metadata.get("source"), "metadata": d.metadata}
    for d in docs
]
sys.modules["rag.retriever"] = _retriever_mod


class StubMLInterface:
    def __init__(self, enable_ml_context=True, mlruns_path=None, run_id=None):
        self.enable_ml_context = enable_ml_context
        self.enricher = None

    def generate_context_string(self, profile):
        return f"profile: {profile}"


_personalization = types.ModuleType("rag.personalization")
_personalization.MLInterface = StubMLInterface
sys.modules["rag.personalization"] = _personalization

from fastapi.testclient import TestClient  # noqa: E402

import app.api as api  # noqa: E402

client = TestClient(api.app)

SAMPLE_CSV = ROOT / "data" / "datasets" / "unified_surveys.csv"


def set_reply(code: str):
    StubLLM.reply = f"```python\n{code}\n```"


def set_raw(text: str):
    StubLLM.reply = text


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


class TestRagConfig(unittest.TestCase):
    def test_reports_the_retrieval_knobs(self):
        body = client.get("/agents/rag/config").json()
        self.assertEqual(body["rerank_top_n"], 5)
        self.assertEqual(body["ensemble_weights"], [0.6, 0.4])
        self.assertEqual(body["similarity_threshold"], 0.0)
        self.assertGreater(body["corpus_size"], 0)

    def test_answer_top_k_is_below_rerank_top_n(self):
        # The agent folds fewer chunks into the prompt than the reranker
        # returns. Surfacing both stops a recall@5 being read as if the LLM
        # had seen 5 chunks.
        body = client.get("/agents/rag/config").json()
        self.assertLess(body["answer_top_k"], body["rerank_top_n"])

    def test_lists_chunks_per_source(self):
        sources = client.get("/agents/rag/config").json()["sources"]
        self.assertTrue(sources)
        self.assertIn("chunks", sources[0])


class TestRagRetrieve(unittest.TestCase):
    def post(self, **body):
        return client.post("/agents/rag/retrieve", json={"question": "q", **body}).json()

    def test_applies_the_configured_threshold(self):
        b = self.post(top_k=8)
        self.assertEqual(b["before_threshold"], 8)
        self.assertEqual(b["dropped_by_threshold"], 3)   # the negative scores
        self.assertEqual(b["retrieved"], 5)
        self.assertFalse(b["empty_context"])

    def test_explicit_null_threshold_disables_filtering(self):
        b = self.post(top_k=8, threshold=None)
        self.assertIsNone(b["threshold"])
        self.assertEqual(b["dropped_by_threshold"], 0)
        self.assertEqual(b["retrieved"], 8)

    def test_high_threshold_reports_empty_context(self):
        b = self.post(top_k=8, threshold=99.0)
        self.assertEqual(b["retrieved"], 0)
        self.assertTrue(b["empty_context"])
        self.assertEqual(b["dropped_by_threshold"], 8)

    def test_top_k_widens_the_reranker_beyond_its_configured_cutoff(self):
        # RERANK_TOP_N is 5; without widening, a top_k of 8 would silently
        # be a top_k of 5 and recall@8 would be a lie.
        self.assertEqual(self.post(top_k=8, threshold=None)["retrieved"], 8)

    def test_reranker_cutoff_is_restored_afterwards(self):
        before = api.rag_agent.vectorstore.base_compressor.top_n
        self.post(top_k=8)
        self.assertEqual(api.rag_agent.vectorstore.base_compressor.top_n, before)

    def test_chunks_expose_the_stable_content_hash(self):
        # What an evaluator matches gold labels on; chunk_id would not survive
        # a re-ingest.
        self.assertIn("content_sha1", self.post(top_k=1)["chunks"][0])

    def test_chunks_carry_stable_labels_and_scores(self):
        chunk = self.post(top_k=3)["chunks"][0]
        self.assertEqual(chunk["rank"], 1)
        self.assertEqual(chunk["source"], "paper1.pdf")    # basename, not a path
        self.assertIn("page", chunk)
        self.assertEqual(chunk["relevance_score"], 5.0)
        self.assertIn("content", chunk)

    def test_scores_descend(self):
        scores = [c["relevance_score"] for c in self.post(top_k=5)["chunks"]]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_include_content_false_omits_the_text(self):
        chunk = self.post(top_k=1, include_content=False)["chunks"][0]
        self.assertNotIn("content", chunk)
        self.assertIn("chars", chunk)

    def test_no_llm_call_is_made(self):
        api.llm.calls.clear()
        self.post(top_k=3)
        self.assertEqual(api.llm.calls, [], "retrieval must not invoke the model")


class TestRagAnswer(unittest.TestCase):
    def setUp(self):
        set_raw("Plant-rich diets lower dietary carbon footprints.")

    def tearDown(self):
        StubLLM.reply = "```python\nresult = len(df)\n```"
        api._conversations.clear()

    def test_answers_with_the_agents_own_top_k(self):
        b = client.post("/agents/rag/answer", json={"question": "why eat less red meat?"}).json()
        self.assertTrue(b["ok"])
        self.assertEqual(b["answer"], "Plant-rich diets lower dietary carbon footprints.")
        self.assertEqual(b["top_k"], 3)
        self.assertEqual(len(b["chunks"]), 3)
        self.assertFalse(b["empty_context"])
        self.assertIn("model", b)
        self.assertGreaterEqual(b["elapsed_ms"], 0)   # stubs are instant

    def test_top_k_override(self):
        b = client.post("/agents/rag/answer",
                        json={"question": "q", "top_k": 5}).json()
        self.assertEqual(len(b["chunks"]), 5)

    def test_prompt_is_withheld_unless_asked_for(self):
        b = client.post("/agents/rag/answer", json={"question": "q"}).json()
        self.assertIsNone(b["prompt"])
        b = client.post("/agents/rag/answer",
                        json={"question": "q", "include_prompt": True}).json()
        self.assertEqual(b["prompt"][0]["role"], "system")
        self.assertIn("Context:", b["prompt"][-1]["content"])

    def test_user_profile_reaches_the_prompt(self):
        b = client.post("/agents/rag/answer", json={
            "question": "q", "user_profile": {"age": 40}, "include_prompt": True,
        }).json()
        self.assertTrue(b["ml_context_used"])
        self.assertIn("profile:", b["prompt"][0]["content"])

    def test_conversation_history_is_shared_with_ask(self):
        client.post("/agents/rag/answer",
                    json={"question": "first", "conversation_id": "c1"})
        self.assertEqual(len(api._conversations["c1"]), 2)
        b = client.post("/agents/rag/answer",
                        json={"question": "second", "conversation_id": "c1",
                              "include_prompt": True}).json()
        roles = [m["role"] for m in b["prompt"]]
        self.assertIn("assistant", roles, "prior turns should be in the prompt")
        self.assertEqual(len(api._conversations["c1"]), 4)

    def test_routing_is_bypassed(self):
        # /ask would ask the model which tool to use first; this must not.
        api.llm.calls.clear()
        client.post("/agents/rag/answer", json={"question": "q"})
        self.assertEqual(len(api.llm.calls), 1, "exactly one generation, no router call")


if __name__ == "__main__":
    unittest.main()
