"""
Create the Qdrant knowledge base and ingest source files into it.

This builds two things from the files in KB_SOURCE_DIR:
  1. A Qdrant collection (dense embeddings) for similarity search.
  2. A JSONL chunk corpus (DOCSTORE_PATH) that rag/retriever.py reloads to
     build the BM25 sparse retriever — BM25 has no persistent index of its
     own, it's rebuilt in-memory from this file at app start-up.

Supported file types: .pdf, .txt, .md, .csv

Files are deduplicated by content before indexing, and hidden/tool-generated
directories (notably Jupyter's .ipynb_checkpoints, which keeps a full copy of
every file you open) are never walked.

Usage:
    python -m ingestion.ingest
    python -m ingestion.ingest --source data/knowledge_base --recreate
    python -m ingestion.ingest --recreate --dry-run          # preview only
    python -m ingestion.ingest --recreate --exclude 'README.md' --min-chars 40
"""
import argparse
import fnmatch
import hashlib
import json
import os
import re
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

# Directories never worth walking into. `.ipynb_checkpoints` is the one that
# actually bites: Jupyter keeps a full copy of every file you open there, so a
# plain os.walk ingests each of those documents twice and the duplicates then
# compete for the handful of slots the reranker returns.
IGNORED_DIR_NAMES = {".ipynb_checkpoints", "__pycache__", ".git", ".svn", ".Trash", "node_modules"}

_WS_RE = re.compile(r"\s+")

# Zero-width and bidi formatting characters. Some of these PDFs (anything
# exported from Google Docs) wrap every individual word in U+202D…U+202C, which
# is invisible on screen but glues itself to the token underneath -- poison for
# keyword search, and noise in anything that reads the corpus by eye.
_INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]")


def clean_text(text: str) -> str:
    """Strip invisible formatting characters left behind by PDF extraction."""
    return _INVISIBLE_RE.sub("", text or "")


def _normalise(text: str) -> str:
    """Whitespace- and invisible-character-insensitive form, used for hashing.

    Stripping the invisibles here means `content_sha1` does not change when a
    later re-ingest cleans them out of the stored text -- so anything keyed on
    that hash (the RAG benchmark's gold labels) survives the cleanup.
    """
    return _WS_RE.sub(" ", clean_text(text).strip())


def content_sha1(text: str) -> str:
    """Stable identity for a chunk's text, independent of the ingest UUID."""
    return hashlib.sha1(_normalise(text).encode("utf-8")).hexdigest()


def _skip_dir(name: str) -> bool:
    return name.startswith(".") or name in IGNORED_DIR_NAMES


def _load_single_file(path: str):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return PyMuPDFLoader(path).load()
    if ext == ".csv":
        return CSVLoader(path).load()
    if ext in (".txt", ".md"):
        return TextLoader(path, encoding="utf-8").load()
    raise ValueError(f"Unsupported file type: {ext}")


def load_documents(source_dir: str, exclude: list[str] | None = None) -> list[Document]:
    """Walk source_dir and load every supported file into Documents.

    Hidden and tool-generated directories are pruned rather than walked --
    see IGNORED_DIR_NAMES. `exclude` is a list of fnmatch patterns tested
    against both the file name and its path relative to source_dir.
    """
    if not os.path.isdir(source_dir):
        raise FileNotFoundError(f"Source folder '{source_dir}' does not exist.")

    exclude = exclude or []
    docs = []
    skipped = 0
    for root, dirs, files in os.walk(source_dir):
        # Prune in place so os.walk never descends into them at all.
        dirs[:] = [d for d in dirs if not _skip_dir(d)]
        for name in sorted(files):
            if name.startswith("."):          # .DS_Store, AppleDouble ._files
                continue
            ext = os.path.splitext(name)[1].lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue
            path = os.path.join(root, name)
            rel = os.path.relpath(path, source_dir)
            if any(fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel, pat) for pat in exclude):
                print(f"⏭️  Excluded {rel}")
                skipped += 1
                continue
            try:
                loaded = _load_single_file(path)
            except Exception as e:
                print(f"⚠️  Skipping {path}: {e}")
                continue
            for d in loaded:
                d.page_content = clean_text(d.page_content)
                d.metadata.setdefault("source", rel)
            docs.extend(loaded)
    if skipped:
        print(f"⏭️  {skipped} file(s) excluded by pattern.")
    return docs


def chunk_documents(docs, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(docs)


def drop_short_chunks(chunks, min_chars: int):
    """Remove chunks too small to answer anything (slide titles, stray lines)."""
    if min_chars <= 0:
        return chunks, []
    kept, dropped = [], []
    for c in chunks:
        (kept if len(_normalise(c.page_content)) >= min_chars else dropped).append(c)
    return kept, dropped


def deduplicate_chunks(chunks):
    """Keep one chunk per distinct text.

    Identical text indexed twice is worse than useless: the reranker returns a
    fixed number of chunks, so each duplicate evicts a chunk that might have
    said something new. The surviving copy records the other files it appeared
    in under `also_in`, so nothing is silently lost.

    Every kept chunk also gets `content_sha1` -- a stable identity that, unlike
    the ingest UUID, survives a later --recreate.
    """
    first_by_hash: dict[str, Document] = {}
    kept, dropped = [], []
    for chunk in chunks:
        digest = content_sha1(chunk.page_content)
        original = first_by_hash.get(digest)
        if original is not None:
            source = chunk.metadata.get("source")
            if source and source != original.metadata.get("source"):
                also = original.metadata.setdefault("also_in", [])
                if source not in also:
                    also.append(source)
            dropped.append(chunk)
            continue
        chunk.metadata["content_sha1"] = digest
        first_by_hash[digest] = chunk
        kept.append(chunk)
    return kept, dropped


def _summarise_dropped(dropped, label: str, limit: int = 8) -> None:
    if not dropped:
        return
    by_source: dict[str, int] = {}
    for chunk in dropped:
        name = os.path.basename(str(chunk.metadata.get("source") or "?"))
        by_source[name] = by_source.get(name, 0) + 1
    print(f"🧹 {len(dropped)} chunk(s) {label}:")
    for name, count in sorted(by_source.items(), key=lambda kv: -kv[1])[:limit]:
        print(f"      {count:5}  {name[:78]}")
    if len(by_source) > limit:
        print(f"      … and {len(by_source) - limit} more file(s)")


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


def _save_docstore(chunks, path=DOCSTORE_PATH, append: bool = False):
    """Persist chunks as JSONL so rag/retriever.py can rebuild BM25 from them.

    `append` must match how the Qdrant collection was written, or the two
    halves of the hybrid retriever end up holding different corpora.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a" if append else "w", encoding="utf-8") as f:
        for d in chunks:
            f.write(json.dumps({"page_content": d.page_content, "metadata": d.metadata}, ensure_ascii=False) + "\n")


def ingest_files(
    source_dir: str = KB_SOURCE_DIR,
    recreate: bool = False,
    *,
    append: bool = False,
    exclude: list[str] | None = None,
    min_chars: int = 0,
    dedupe: bool = True,
    dry_run: bool = False,
) -> int:
    """
    Build (or rebuild) the Qdrant collection from every supported file under
    `source_dir`, and persist the chunk corpus for the BM25 side of the
    hybrid retriever.

    Duplicate text is dropped before indexing (see deduplicate_chunks), and
    `dry_run` reports what would be ingested without writing anything.

    Returns the number of chunks ingested.
    """
    print(f"📂 Loading files from '{source_dir}' ...")
    raw_docs = load_documents(source_dir, exclude=exclude)
    if not raw_docs:
        print("⚠️  No supported files found (.pdf, .txt, .md, .csv) — nothing to ingest.")
        return 0
    print(f"📄 Loaded {len(raw_docs)} document(s).")

    chunks = chunk_documents(raw_docs)
    print(f"✂️  Split into {len(chunks)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}).")
    before = len(chunks)

    if min_chars > 0:
        chunks, too_short = drop_short_chunks(chunks, min_chars)
        _summarise_dropped(too_short, f"shorter than {min_chars} characters")

    if dedupe:
        chunks, duplicates = deduplicate_chunks(chunks)
        _summarise_dropped(duplicates, "dropped as duplicate text")

    for chunk in chunks:
        chunk.metadata.setdefault("id", str(uuid.uuid4()))

    removed = before - len(chunks)
    if removed:
        print(f"📉 {before} → {len(chunks)} chunks ({removed} removed, {removed / before:.1%}).")

    if dry_run:
        sources = {os.path.basename(str(c.metadata.get("source"))) for c in chunks}
        print(f"\n🔍 Dry run — nothing written. Would index {len(chunks)} chunks "
              f"from {len(sources)} file(s).")
        return len(chunks)

    embeddings = CustomEmbeddings(EMBEDDING_MODEL)
    embedding_dim = len(embeddings.embed_query("dimension probe"))
    client = create_database(embedding_dim=embedding_dim, recreate=recreate)

    try:
        # Re-running without --recreate used to ADD a second copy of every
        # chunk to Qdrant while _save_docstore OVERWROTE the docstore -- so
        # dense retrieval and BM25 ended up holding different corpora, with
        # nothing to warn you. Refuse that combination outright.
        if not recreate and not append:
            existing = client.count(QDRANT_COLLECTION_NAME).count
            if existing:
                client.close()
                raise SystemExit(
                    f"❌ Collection '{QDRANT_COLLECTION_NAME}' already holds {existing} points.\n"
                    f"   Ingesting again would add a second copy of every chunk while the\n"
                    f"   docstore is overwritten, leaving BM25 and dense retrieval out of sync.\n"
                    f"     --recreate   rebuild from scratch (usually what you want)\n"
                    f"     --append     add to what is there (only if the sources are new)"
                )

        from langchain_qdrant import QdrantVectorStore

        vectorstore = QdrantVectorStore(
            client=client,
            collection_name=QDRANT_COLLECTION_NAME,
            embedding=embeddings,
        )
        vectorstore.add_documents(chunks)
        indexed = client.count(QDRANT_COLLECTION_NAME).count
    finally:
        client.close()  # release the on-disk lock so the app can reopen it later

    _save_docstore(chunks, append=append)

    docstore_lines = sum(1 for line in open(DOCSTORE_PATH, encoding="utf-8") if line.strip())
    print(f"✅ Ingested {len(chunks)} chunks into Qdrant collection '{QDRANT_COLLECTION_NAME}'.")
    print(f"📝 Saved chunk corpus to '{DOCSTORE_PATH}' for BM25 retrieval.")
    if indexed == docstore_lines:
        print(f"🔗 Qdrant and docstore agree: {indexed} chunks each.")
    else:
        print(f"⚠️  MISMATCH — Qdrant has {indexed} points but the docstore has "
              f"{docstore_lines} lines. Dense and BM25 retrieval now see different "
              f"corpora; re-run with --recreate.")
    return len(chunks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create the Qdrant DB and ingest files into it.")
    parser.add_argument("--source", default=KB_SOURCE_DIR, help="Folder with source files (pdf, txt, md, csv).")
    parser.add_argument("--recreate", action="store_true", help="Drop and recreate the collection before ingesting.")
    parser.add_argument("--append", action="store_true",
                        help="Add to an existing collection instead of rebuilding (docstore is appended too).")
    parser.add_argument("--exclude", action="append", default=[], metavar="PATTERN",
                        help="Skip files matching this glob; repeatable (e.g. --exclude 'README.md').")
    parser.add_argument("--min-chars", type=int, default=0, metavar="N",
                        help="Drop chunks shorter than N characters after whitespace collapsing (0 = keep all).")
    parser.add_argument("--keep-duplicates", action="store_true",
                        help="Index duplicate text instead of keeping one copy of each.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Report what would be ingested without touching Qdrant or the docstore.")
    args = parser.parse_args()
    ingest_files(
        source_dir=args.source,
        recreate=args.recreate,
        append=args.append,
        exclude=args.exclude,
        min_chars=args.min_chars,
        dedupe=not args.keep_duplicates,
        dry_run=args.dry_run,
    )
