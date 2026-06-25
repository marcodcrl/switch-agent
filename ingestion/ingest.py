"""
Create the Qdrant knowledge base and ingest source files into it.

This builds two things from the files in KB_SOURCE_DIR:
  1. A Qdrant collection (dense embeddings) for similarity search.
  2. A JSONL chunk corpus (DOCSTORE_PATH) that rag/retriever.py reloads to
     build the BM25 sparse retriever — BM25 has no persistent index of its
     own, it's rebuilt in-memory from this file at app start-up.

Supported file types: .pdf, .txt, .md, .csv

Usage:
    python -m ingestion.ingest
    python -m ingestion.ingest --source data/knowledge_base --recreate
"""
import argparse
import json
import os
import uuid

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader, CSVLoader
from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance

from core.config import (
    QDRANT_DIR,
    QDRANT_COLLECTION_NAME,
    EMBEDDING_MODEL,
    KB_SOURCE_DIR,
    DOCSTORE_PATH,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)
from rag.retriever import CustomEmbeddings

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv"}


def _load_single_file(path: str):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return PyMuPDFLoader(path).load()
    if ext == ".csv":
        return CSVLoader(path).load()
    if ext in (".txt", ".md"):
        return TextLoader(path, encoding="utf-8").load()
    raise ValueError(f"Unsupported file type: {ext}")


def load_documents(source_dir: str) -> list[Document]:
    """Walk source_dir and load every supported file into Documents."""
    if not os.path.isdir(source_dir):
        raise FileNotFoundError(f"Source folder '{source_dir}' does not exist.")

    docs = []
    for root, _, files in os.walk(source_dir):
        for name in sorted(files):
            ext = os.path.splitext(name)[1].lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue
            path = os.path.join(root, name)
            try:
                loaded = _load_single_file(path)
            except Exception as e:
                print(f"⚠️  Skipping {path}: {e}")
                continue
            for d in loaded:
                d.metadata.setdefault("source", os.path.relpath(path, source_dir))
            docs.extend(loaded)
    return docs


def chunk_documents(docs, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(docs)


def create_database(embedding_dim: int = None, recreate: bool = False) -> QdrantClient:
    """
    Create (or open) the on-disk Qdrant collection used for dense retrieval.

    Safe to call repeatedly: if the collection already exists it's reused
    unless `recreate=True`, in which case it's dropped and rebuilt empty.
    """
    os.makedirs(QDRANT_DIR, exist_ok=True)
    client = QdrantClient(path=QDRANT_DIR)

    if embedding_dim is None:
        embedding_dim = len(CustomEmbeddings(EMBEDDING_MODEL).embed_query("dimension probe"))

    existing = {c.name for c in client.get_collections().collections}

    if QDRANT_COLLECTION_NAME in existing and recreate:
        client.delete_collection(QDRANT_COLLECTION_NAME)
        existing.discard(QDRANT_COLLECTION_NAME)

    if QDRANT_COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=QDRANT_COLLECTION_NAME,
            vectors_config=VectorParams(size=embedding_dim, distance=Distance.COSINE),
        )
        print(f"🆕 Created Qdrant collection '{QDRANT_COLLECTION_NAME}' (dim={embedding_dim}).")
    else:
        print(f"📦 Reusing existing Qdrant collection '{QDRANT_COLLECTION_NAME}'.")

    return client


def _save_docstore(chunks, path=DOCSTORE_PATH):
    """Persist chunks as JSONL so rag/retriever.py can rebuild BM25 from them."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for d in chunks:
            f.write(json.dumps({"page_content": d.page_content, "metadata": d.metadata}, ensure_ascii=False) + "\n")


def ingest_files(source_dir: str = KB_SOURCE_DIR, recreate: bool = False) -> int:
    """
    Build (or rebuild) the Qdrant collection from every supported file under
    `source_dir`, and persist the chunk corpus for the BM25 side of the
    hybrid retriever.

    Returns the number of chunks ingested.
    """
    print(f"📂 Loading files from '{source_dir}' ...")
    raw_docs = load_documents(source_dir)
    if not raw_docs:
        print("⚠️  No supported files found (.pdf, .txt, .md, .csv) — nothing to ingest.")
        return 0
    print(f"📄 Loaded {len(raw_docs)} document(s).")

    chunks = chunk_documents(raw_docs)
    for chunk in chunks:
        chunk.metadata.setdefault("id", str(uuid.uuid4()))
    print(f"✂️  Split into {len(chunks)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}).")

    embeddings = CustomEmbeddings(EMBEDDING_MODEL)
    embedding_dim = len(embeddings.embed_query("dimension probe"))
    client = create_database(embedding_dim=embedding_dim, recreate=recreate)

    try:
        from langchain_qdrant import QdrantVectorStore

        vectorstore = QdrantVectorStore(
            client=client,
            collection_name=QDRANT_COLLECTION_NAME,
            embedding=embeddings,
        )
        vectorstore.add_documents(chunks)
    finally:
        client.close()  # release the on-disk lock so the app can reopen it later

    _save_docstore(chunks)
    print(f"✅ Ingested {len(chunks)} chunks into Qdrant collection '{QDRANT_COLLECTION_NAME}'.")
    print(f"📝 Saved chunk corpus to '{DOCSTORE_PATH}' for BM25 retrieval.")
    return len(chunks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create the Qdrant DB and ingest files into it.")
    parser.add_argument("--source", default=KB_SOURCE_DIR, help="Folder with source files (pdf, txt, md, csv).")
    parser.add_argument("--recreate", action="store_true", help="Drop and recreate the collection before ingesting.")
    args = parser.parse_args()
    ingest_files(source_dir=args.source, recreate=args.recreate)
