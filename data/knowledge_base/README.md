# Knowledge base source files

Drop the files you want in the RAG knowledge base here. Supported types:

- `.pdf`
- `.txt`
- `.md`
- `.csv`

Subfolders are scanned too. Once files are in place, build/populate the
Qdrant database with:

```bash
python -m ingestion.ingest
```

Add `--recreate` to wipe and rebuild the collection from scratch instead of
adding to it, and `--source <path>` to ingest from a different folder.
