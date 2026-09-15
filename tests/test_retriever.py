"""Tests for the BM25 tokenisation fix in rag/retriever.py.

retriever.py imports langchain, qdrant and sentence-transformers at module
level; none of that is needed to check how text is tokenised, so they are
stubbed. `bm25_preprocess` itself is the real function.

    python -m unittest discover tests
"""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _module(name, **attrs):
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    sys.modules[name] = mod
    return mod


_module("langchain_core")
_module("langchain_core.documents", Document=object, BaseDocumentCompressor=object)
_module("langchain_core.embeddings", Embeddings=object)
_module("sentence_transformers", SentenceTransformer=object)
_module("langchain")
_module("langchain.retrievers")
_module("langchain.retrievers.ensemble", EnsembleRetriever=object)
_module("langchain.retrievers.contextual_compression", ContextualCompressionRetriever=object)
_module("langchain_community")
_module("langchain_community.retrievers", BM25Retriever=object)
_module("langchain_community.cross_encoders", HuggingFaceCrossEncoder=object)
_module("langchain_community.cross_encoders.base", BaseCrossEncoder=object)
_module("langchain_qdrant", QdrantVectorStore=object)
_module("qdrant_client", QdrantClient=object)

# Other test modules install a stub under this name; force the real one.
sys.modules.pop("rag.retriever", None)
from rag.retriever import bm25_preprocess  # noqa: E402


class TestBM25Tokenisation(unittest.TestCase):
    """langchain's default is text.split(). Everything below is a term that
    default would have made unmatchable."""

    def test_lowercases(self):
        self.assertEqual(bm25_preprocess("The Rome Hub"), ["the", "rome", "hub"])

    def test_strips_punctuation(self):
        # "Rome)," and "Rome" were two unrelated BM25 terms before.
        self.assertEqual(bm25_preprocess("Rome), meat."), ["rome", "meat"])

    def test_strips_invisible_bidi_marks(self):
        # 45% of the corpus wraps every word in these.
        self.assertEqual(bm25_preprocess("‭meat‬ ‭Rome‬"), ["meat", "rome"])

    def test_keeps_accented_letters(self):
        # The Gothenburg material is Swedish; \w+ must not split these.
        self.assertEqual(bm25_preprocess("hållbar och hälsosam"), ["hållbar", "och", "hälsosam"])

    def test_query_and_document_agree(self):
        # The same function is applied to both sides by BM25Retriever, which is
        # the whole point -- a query term must be able to equal a stored term.
        document = bm25_preprocess("‭Red‬ ‭meat,‬ consumption")
        self.assertTrue(set(bm25_preprocess("red meat")) <= set(document))

    def test_handles_empty_and_none(self):
        self.assertEqual(bm25_preprocess(""), [])
        self.assertEqual(bm25_preprocess(None), [])

    def test_run_together_text_is_still_one_token(self):
        # D4.1's extraction lost its spaces; no tokeniser can rescue that, and
        # the test records the limitation rather than pretending otherwise.
        self.assertEqual(bm25_preprocess("Thisreportconcerns"), ["thisreportconcerns"])


if __name__ == "__main__":
    unittest.main()
