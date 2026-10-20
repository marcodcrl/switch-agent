"""
Hybrid retrieval pipeline for the RAG agent.

Replaces the old plain-similarity Chroma retriever with:
  1. a dense retriever backed by Qdrant (embedding similarity)
  2. a sparse BM25 retriever (keyword overlap) over the same chunk corpus
  3. an EnsembleRetriever that fuses both result sets
  4. a cross-encoder reranker that reorders the fused results

`load_vectorstore()` / `retrieve_context()` keep their old names and
signatures so `rag/agent.py` doesn't need to change.
"""
import json
import os
import re

from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_core.embeddings import Embeddings
from pydantic import ConfigDict
from sentence_transformers import SentenceTransformer

try:  # langchain 0.3.x
    from langchain.retrievers.ensemble import EnsembleRetriever
    from langchain.retrievers.contextual_compression import (
        ContextualCompressionRetriever,
    )
except ImportError:  # langchain >= 1.0 moved these to the langchain-classic package
    from langchain_classic.retrievers.ensemble import EnsembleRetriever
    from langchain_classic.retrievers.contextual_compression import (
        ContextualCompressionRetriever,
    )
from langchain_community.retrievers import BM25Retriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.cross_encoders.base import BaseCrossEncoder
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from core.config import (
    QDRANT_DIR,
    QDRANT_COLLECTION_NAME,
    EMBEDDING_MODEL,
    DOCSTORE_PATH,
    DENSE_K,
    BM25_K,
    ENSEMBLE_WEIGHTS,
    RERANK_TOP_N,
    RERANKER_MODEL,
    RAG_SIMILARITY_THRESHOLD,
)


# BM25 tokenisation --------------------------------------------------------
# langchain's BM25Retriever defaults to `text.split()`: raw whitespace, no
# lowercasing, no punctuation stripping. That makes "Rome),", "Rome" and "rome"
# three unrelated terms, so an ordinary query misses most of what it should
# match. It is worse here because several of the source PDFs were exported with
# invisible bidi marks (U+202A-202E) wrapped around every single word -- 45% of
# the corpus -- which glue themselves to each token and make those passages
# effectively unreachable by keyword search.
#
# \w+ drops punctuation and format characters alike, and keeps accented
# letters, which the Swedish material needs. The same function is applied to
# the query, so both sides agree.
_BM25_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def bm25_preprocess(text: str) -> list[str]:
    """Lowercase word tokens for BM25 indexing and querying."""
    return _BM25_TOKEN_RE.findall((text or "").lower())


class CustomEmbeddings(Embeddings):
    """Thin LangChain-compatible wrapper around a SentenceTransformer model.

    Subclasses langchain_core's `Embeddings` ABC — QdrantVectorStore does an
    isinstance check on the embedding object and rejects anything that
    merely duck-types embed_documents/embed_query without inheriting it.
    """

    def __init__(self, model_name):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts):
        return self.model.encode(texts).tolist()

    def embed_query(self, text):
        return self.model.encode([text])[0].tolist()


class ScoringCrossEncoderReranker(BaseDocumentCompressor):
    """Reorders documents by cross-encoder relevance, like langchain's
    CrossEncoderReranker, but also writes the score onto each document's
    metadata as "relevance_score".

    langchain's own CrossEncoderReranker computes the scores, sorts by them,
    and then discards them -- the returned Documents carry no trace of the
    score. That silently breaks retrieve_context()'s threshold filtering
    below: `d.metadata.get("relevance_score", float("-inf"))` always falls
    back to -inf, so every document fails the `>= threshold` check and
    retrieve_context() returns an empty list no matter how relevant the
    results actually are.
    """

    model: BaseCrossEncoder
    top_n: int = 3

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    def compress_documents(self, documents, query, callbacks=None):
        documents = list(documents)
        if not documents:
            return documents
        scores = self.model.score([(query, doc.page_content) for doc in documents])
        for doc, score in zip(documents, scores):
            doc.metadata["relevance_score"] = float(score)
        ranked = sorted(documents, key=lambda d: d.metadata["relevance_score"], reverse=True)
        return ranked[: self.top_n]


# Cross-encoder is expensive to load (downloads + initializes a transformer
# model) so it's kept as a process-wide singleton instead of reloading it
# every time a retriever is built.
_cross_encoder = None


def _get_reranker(top_n=RERANK_TOP_N):
    global _cross_encoder
    if _cross_encoder is None:
        _cross_encoder = HuggingFaceCrossEncoder(model_name=RERANKER_MODEL)
    return ScoringCrossEncoderReranker(model=_cross_encoder, top_n=top_n)


def load_vector_client() -> QdrantClient:
    """Open the on-disk Qdrant store created by ingestion/ingest.py."""
    if not os.path.exists(QDRANT_DIR):
        raise FileNotFoundError(
            f"No Qdrant DB found at '{QDRANT_DIR}'. Run "
            f"`python -m ingestion.ingest` first to create and populate it."
        )
    return QdrantClient(path=QDRANT_DIR)


def load_dense_retriever(k=DENSE_K):
    """Dense (embedding similarity) retriever backed by Qdrant."""
    client = load_vector_client()
    embeddings = CustomEmbeddings(EMBEDDING_MODEL)
    vectorstore = QdrantVectorStore(
        client=client,
        collection_name=QDRANT_COLLECTION_NAME,
        embedding=embeddings,
    )
    return vectorstore.as_retriever(search_kwargs={"k": k})


def _load_corpus(docstore_path=DOCSTORE_PATH):
    if not os.path.exists(docstore_path):
        raise FileNotFoundError(
            f"No document store found at '{docstore_path}'. Run "
            f"`python -m ingestion.ingest` first to create and populate it."
        )
    docs = []
    with open(docstore_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            docs.append(Document(page_content=record["page_content"], metadata=record["metadata"]))
    return docs


def load_bm25_retriever(k=BM25_K, docstore_path=DOCSTORE_PATH):
    """Sparse (keyword) retriever built from the chunk corpus saved at ingest time.

    The BM25 index lives only in memory and is rebuilt from the docstore every
    time this is called, so changing `bm25_preprocess` takes effect on the next
    restart -- no re-ingest needed.
    """
    docs = _load_corpus(docstore_path)
    bm25 = BM25Retriever.from_documents(docs, preprocess_func=bm25_preprocess)
    bm25.k = k
    return bm25


def build_hybrid_retriever(weights=ENSEMBLE_WEIGHTS):
    """Fuse dense + sparse retrieval, then rerank the fused results."""
    dense_retriever = load_dense_retriever()
    bm25_retriever = load_bm25_retriever()

    ensemble_retriever = EnsembleRetriever(
        retrievers=[dense_retriever, bm25_retriever],
        weights=list(weights),
    )

    return ContextualCompressionRetriever(
        base_compressor=_get_reranker(),
        base_retriever=ensemble_retriever,
    )


def load_vectorstore():
    """
    Backward-compatible entry point used by rag/agent.py.
    Despite the name, this now returns the full hybrid (Qdrant + BM25 +
    cross-encoder rerank) retriever rather than a raw vectorstore.
    """
    return build_hybrid_retriever()


def retrieve_context(retriever, query, k=5, threshold=RAG_SIMILARITY_THRESHOLD):
    """Run the hybrid+reranked retriever and return up to k documents.

    If `threshold` is set, only documents whose cross-encoder relevance_score
    meets or exceeds it are returned — prevents low-quality matches from
    polluting the LLM context.
    """
    docs = retriever.invoke(query)
    if threshold is not None:
        docs = [d for d in docs if d.metadata.get("relevance_score", float("-inf")) >= threshold]
    return docs[:k]


def format_sources(docs):
    """Turn retrieved Documents into plain dicts, e.g. for an API response."""
    return [
        {
            "content": d.page_content,
            "source": d.metadata.get("source"),
            "metadata": d.metadata,
        }
        for d in docs
    ]


def get_corpus_size(docstore_path=DOCSTORE_PATH) -> int:
    """Number of chunks currently indexed — handy for a quick health check."""
    if not os.path.exists(docstore_path):
        return 0
    with open(docstore_path, "r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())
