Steps:

1- clone repo:

```bash
git clone https://github.com/marcodcrl/switch-agent.git
cd switch-agent
git checkout artifacts_support
```

2- install dependencies:

```bash

pip install torch==2.3.1+cu118 torchvision==0.18.1+cu118 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

3- create the Qdrant knowledge base and ingest your source files (.pdf, .txt, .md, .csv) from `data/knowledge_base/`:

```bash
python -m ingestion.ingest
python -m ingestion.ingest --recreate --dry-run                 # preview, writes nothing
python -m ingestion.ingest --recreate --exclude 'README.md' 
# python -m ingestion.ingest --source data/knowledge_base --recreate
```

4- launch the API server:

```bash
uvicorn app.api:app --host 127.0.0.1 --port 8001 --reload
```

Or use the interactive CLI / Streamlit UI instead:

```bash
module load cuda-toolkit/12.9
python -m app.cli
streamlit run app/streamlit_app.py
```

5- The current behavior is to use the provided `mlruns/` folder to load the personalization model with run id `"98c02673ce8c44a3b68ec64732a164cb"`. To customize, edit `core/config.py` (`MLRUNS_DIR`, `DEFAULT_MLFLOW_RUN_ID`) or pass different values where `EnhancedRAGAgent` is constructed:

```python
agent = EnhancedRAGAgent(
    llm,
    enable_ml_context=True,
    mlruns_path=<path_to_mlruns>,  # path to mlruns folder
    run_id=<run_id>,
)
```

6- To run the machine learning experiments, use this repo: https://github.com/marcodcrl/switchquest-xai.git and checkout to branch "en_version"

## Querying the pandas agent directly

`/ask` routes each question through the planner, which decides between RAG and
the pandas agent. Sometimes you want the pandas agent on its own — to evaluate
it, or to run a known-tabular question without paying for a routing call. These
endpoints do that:

| Endpoint | What it does |
|---|---|
| `POST /agents/pandas/solve` | write pandas for one question, run it, return the code and exactly what it printed |
| `POST /agents/pandas/batch` | the same, for a list of questions |
| `GET /datasets` | CSVs the pandas agent can be pointed at |
| `POST /datasets` | register one, by server path or by uploading its contents inline |
| `DELETE /datasets/{name}` | unregister one |

```bash
curl -X POST localhost:8001/agents/pandas/solve \
  -H 'Content-Type: application/json' \
  -d '{"question": "How many rows does the dataset contain?"}'
```

```jsonc
{ "ok": true,
  "code": "result = len(df)",
  "output": "1657",
  "answer": "1657",
  "attempts": 1,
  "model": "bartowski/microsoft_Phi-4-mini-instruct-GGUF/…Q4_K_M.gguf",
  "elapsed_ms": 8123.4,
  "error": null }
```

`output` is the verbatim printed form of the answer, rendered inside the sandbox
while the value was still a real DataFrame/Series — so a table comes back the
way pandas prints it, not as the records dict `answer` carries for a
non-scalar. `attempts` counts the fix-and-retry rounds; pass
`include_attempts: true` for the code and error of each one. Code that never
runs returns `ok: false` with the last error rather than a 500, so a caller
scoring many questions gets a record for every one.

Registering a dataset does **not** copy it into `data/datasets/`, so it never
changes `dataset_summary()` and the planner's routing behind `/ask` stays
exactly as it was. Set `ALLOW_LOCAL_PATHS=0` to refuse dataset references by
path and accept only registered names.

### Benchmarking

These endpoints are what the **switch-pandas-benchmark** repo drives: 105 pandas
questions (Easy/Medium/Hard) about the survey dataset, graded against verified
expected answers. Start this API on port 8001 and run `python3 evaluate.py`
there.

```bash
python -m unittest discover tests   # API + sandbox tests, model stubbed out
```

## Sandbox notes

Generated code runs in a separate subprocess with a hard timeout and a
restricted set of builtins (`agents/sandbox.py`). Three things are worth
knowing, all of them surfaced by running the benchmark:

- **One namespace, not two.** The snippet is exec'd with a single globals dict.
  With separate globals/locals, a comprehension body cannot see names the
  snippet itself defined — `scores = {...}` followed by
  `{k: scores[k] for k in ...}` raised `NameError`. Generated code hits that
  shape constantly.
- **Imports are allow-listed, not removed.** Dropping `__import__` entirely also
  breaks pandas: several operations import lazily from the calling frame
  (`Timestamp.strftime` pulls in `_strptime`/`locale`) and failed with
  `KeyError: '__import__'`. `_ALLOWED_IMPORT_ROOTS` permits the stdlib and data
  modules pandas reaches for; `import os` still raises `ImportError`.
- **`ast` is in scope.** Several columns in the survey data hold stringified
  Python lists (`"['Never']"`), so `ast.literal_eval` is needed to answer
  anything about the multi-select questions. The system prompt says so too.

With those in place all 105 benchmark reference solutions run in the sandbox and
print byte-identical output, so a failed benchmark task is the model's doing and
not the harness's.

## Project layout

```
app/        entry points: api.py (FastAPI), cli.py (REPL), streamlit_app.py
agents/     pandas code agent (pandas_agent.py), planner (planner.py),
            prompts (prompts.py) and the subprocess sandbox (sandbox.py)
tests/      API + sandbox tests (model stubbed, no GPU needed)
core/       shared config (core/config.py)
ingestion/  knowledge base ingestion (ingestion/ingest.py)
llm/        local LLM loader + prompt templates
rag/        retrieval (rag/retriever.py), prompts (rag/prompts.py),
            agent (rag/agent.py), and the rag/personalization/ subpackage
            for the optional ML user-profile enrichment
data/       knowledge_base/ (source files) + docstore.jsonl (chunk corpus)
qdrant_db/  on-disk Qdrant vector store (generated by ingestion)
mlruns/     MLflow run artifacts for the personalization model
models/     local fallback artifacts for the personalization model
```
