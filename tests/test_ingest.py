"""Tests for ingestion/ingest.py -- the walk, the dedupe, the length filter.

ingest.py imports langchain, qdrant and sentence-transformers at module level;
none of that is needed to check which files get walked or which chunks survive,
so those are stubbed. load_documents, drop_short_chunks and deduplicate_chunks
are the real functions.

    python -m unittest discover tests
"""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


class Document:
    def __init__(self, page_content="", metadata=None):
        self.page_content = page_content
        self.metadata = dict(metadata or {})


def _module(name, **attrs):
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    sys.modules[name] = mod
    return mod


class _TextLoader:
    def __init__(self, path, encoding="utf-8"):
        self.path = path

    def load(self):
        # Deliberately sets no "source" -- ingest.py fills in the relative path.
        return [Document(Path(self.path).read_text(encoding="utf-8"))]


class _Splitter:
    def __init__(self, chunk_size=800, chunk_overlap=100):
        pass

    def split_documents(self, docs):
        return list(docs)


_module("langchain_core")
_module("langchain_core.documents", Document=Document, BaseDocumentCompressor=object)
_module("langchain_text_splitters", RecursiveCharacterTextSplitter=_Splitter)
_module("langchain_community")
_module("langchain_community.document_loaders",
        PyMuPDFLoader=_TextLoader, TextLoader=_TextLoader, CSVLoader=_TextLoader)
_module("qdrant_client", QdrantClient=object)
_module("qdrant_client.http")
_module("qdrant_client.http.models", VectorParams=object, Distance=types.SimpleNamespace(COSINE="cosine"))
_module("rag.retriever", CustomEmbeddings=object)

from ingestion import ingest  # noqa: E402


def write_tree(root: Path, files: dict[str, str]):
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


class TestWalk(unittest.TestCase):
    def sources(self, files, **kwargs):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_tree(root, files)
            docs = ingest.load_documents(str(root), **kwargs)
            return sorted(d.metadata["source"] for d in docs)

    def test_ipynb_checkpoints_are_not_walked(self):
        # The actual cause of the duplicated corpus: Jupyter keeps a full copy
        # of every file you open in there.
        found = self.sources({
            "paper.txt": "real content",
            ".ipynb_checkpoints/paper-checkpoint.txt": "real content",
        })
        self.assertEqual(found, ["paper.txt"])

    def test_nested_checkpoints_are_not_walked(self):
        found = self.sources({
            "sub/paper.txt": "a",
            "sub/.ipynb_checkpoints/paper-checkpoint.txt": "a",
        })
        self.assertEqual(found, ["sub/paper.txt"])

    def test_other_hidden_and_tool_dirs_are_skipped(self):
        found = self.sources({
            "keep.txt": "a",
            ".git/config.txt": "b",
            "__pycache__/x.txt": "c",
            ".hidden/y.txt": "d",
        })
        self.assertEqual(found, ["keep.txt"])

    def test_hidden_files_are_skipped(self):
        found = self.sources({"keep.txt": "a", ".DS_Store.txt": "b", "._resource.txt": "c"})
        self.assertEqual(found, ["keep.txt"])

    def test_exclude_patterns(self):
        found = self.sources({"keep.txt": "a", "README.md": "b", "notes/README.md": "c"},
                             exclude=["README.md"])
        self.assertEqual(found, ["keep.txt"])

    def test_unsupported_extensions_ignored(self):
        found = self.sources({"keep.txt": "a", "image.png": "b"})
        self.assertEqual(found, ["keep.txt"])


class TestDeduplicate(unittest.TestCase):
    def test_keeps_one_copy_of_identical_text(self):
        chunks = [Document("same text", {"source": "a.pdf"}),
                  Document("same text", {"source": "b.pdf"}),
                  Document("other", {"source": "c.pdf"})]
        kept, dropped = ingest.deduplicate_chunks(chunks)
        self.assertEqual(len(kept), 2)
        self.assertEqual(len(dropped), 1)
        self.assertEqual(kept[0].metadata["source"], "a.pdf")

    def test_records_where_else_the_text_appeared(self):
        chunks = [Document("same", {"source": "a.pdf"}), Document("same", {"source": "b.pdf"})]
        kept, _ = ingest.deduplicate_chunks(chunks)
        self.assertEqual(kept[0].metadata["also_in"], ["b.pdf"])

    def test_ignores_whitespace_differences(self):
        chunks = [Document("a  b\nc", {"source": "x"}), Document("a b c", {"source": "y"})]
        kept, dropped = ingest.deduplicate_chunks(chunks)
        self.assertEqual((len(kept), len(dropped)), (1, 1))

    def test_stamps_a_stable_content_hash(self):
        kept, _ = ingest.deduplicate_chunks([Document("hello", {"source": "x"})])
        self.assertEqual(kept[0].metadata["content_sha1"], ingest.content_sha1("hello"))

    def test_same_file_twice_collapses_entirely(self):
        # What the checkpoint copies looked like before the walk was fixed.
        body = [Document(f"chunk {i}", {"source": "paper.pdf"}) for i in range(5)]
        copy = [Document(f"chunk {i}", {"source": "paper-checkpoint.pdf"}) for i in range(5)]
        kept, dropped = ingest.deduplicate_chunks(body + copy)
        self.assertEqual(len(kept), 5)
        self.assertEqual(len(dropped), 5)


class TestTextCleanup(unittest.TestCase):
    DIRTY = "\u202dSustainable\u202c \u202dfood\u202c \u202dsystems.\u202c"

    def test_strips_invisible_characters(self):
        self.assertEqual(ingest.clean_text(self.DIRTY), "Sustainable food systems.")

    def test_leaves_ordinary_text_alone(self):
        self.assertEqual(ingest.clean_text("Sustainable food."), "Sustainable food.")

    def test_content_hash_is_blind_to_them(self):
        # So a later re-ingest that cleans the text does not invalidate every
        # gold label in the RAG benchmark.
        self.assertEqual(ingest.content_sha1(self.DIRTY),
                         ingest.content_sha1("Sustainable food systems."))

    def test_loaded_documents_are_cleaned(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_tree(root, {"doc.txt": self.DIRTY})
            docs = ingest.load_documents(str(root))
            self.assertEqual(docs[0].page_content, "Sustainable food systems.")

    def test_dedupe_sees_clean_and_dirty_as_the_same_chunk(self):
        kept, dropped = ingest.deduplicate_chunks([
            Document(self.DIRTY, {"source": "a.pdf"}),
            Document("Sustainable food systems.", {"source": "b.pdf"}),
        ])
        self.assertEqual((len(kept), len(dropped)), (1, 1))


class TestShortChunks(unittest.TestCase):
    def test_drops_below_threshold(self):
        chunks = [Document("x" * 10, {}), Document("y" * 100, {})]
        kept, dropped = ingest.drop_short_chunks(chunks, 50)
        self.assertEqual((len(kept), len(dropped)), (1, 1))

    def test_zero_keeps_everything(self):
        chunks = [Document("x", {}), Document("y" * 100, {})]
        kept, dropped = ingest.drop_short_chunks(chunks, 0)
        self.assertEqual((len(kept), len(dropped)), (2, 0))


if __name__ == "__main__":
    unittest.main()
