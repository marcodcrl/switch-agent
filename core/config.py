import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------- Embeddings ----------------
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ---------------- Qdrant (dense vector store) ----------------
# Embedded, on-disk Qdrant — no server/Docker required.
QDRANT_DIR = os.path.join(BASE_DIR, "qdrant_db")
QDRANT_COLLECTION_NAME = "dieta_co2"

# ---------------- Knowledge base source files / BM25 corpus ----------------
# Drop .pdf / .txt / .md / .csv files here and run `python -m ingestion.ingest`.
KB_SOURCE_DIR = os.path.join(BASE_DIR, "data", "knowledge_base")
# Chunk corpus persisted at ingest time so BM25Retriever can be rebuilt at
# app start-up without touching the Qdrant client.
DOCSTORE_PATH = os.path.join(BASE_DIR, "data", "docstore.jsonl")
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

# ---------------- Hybrid retrieval (dense + BM25 -> ensemble -> rerank) ----------------
DENSE_K = 20
BM25_K = 20
ENSEMBLE_WEIGHTS = (0.6, 0.4)  # [dense, bm25]
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_TOP_N = 5
# Minimum cross-encoder relevance score to include a chunk in the LLM context.
# Scores are in roughly (-inf, +inf); 0.0 is a reasonable starting threshold
# that drops clearly irrelevant results while keeping genuinely relevant ones.
# Set to None to disable filtering entirely.
RAG_SIMILARITY_THRESHOLD = None

# ---------------- LLM (llama.cpp GGUF, auto-downloaded from HF) ----------------
LLM_REPO_ID =  "unsloth/gemma-4-31B-it-GGUF" # "bartowski/microsoft_Phi-4-mini-instruct-GGUF"
LLM_GGUF_FILENAME = "gemma-4-31B-it-Q8_0.gguf" # ""microsoft_Phi-4-mini-instruct-Q4_K_M.gguf"
LLM_CTX_SIZE = 4096
# -1 offloads all layers to GPU; requires llama-cpp-python built with CUDA
# support (see requirements.txt). Use 0 to force CPU-only.
LLM_GPU_LAYERS = -1

# Max prior chat turns (user+assistant messages) kept when building a prompt.
# Keeps multi-turn conversations from growing unbounded into the LLM's
# limited context window.
MAX_HISTORY_MESSAGES = 12

# ---------------- ML personalization (optional) ----------------
MLRUNS_DIR = os.path.join(BASE_DIR, "mlruns")
DEFAULT_MLFLOW_RUN_ID = "98c02673ce8c44a3b68ec64732a164cb"
MODELS_DIR = os.path.join(BASE_DIR, "models")  # local fallback artifacts

# ---------------- Tool-using agents (pandas code agent + planner) ----------------
# Fixed dataset(s) the pandas agent is allowed to query. Drop .csv files here.
DATASETS_DIR = os.path.join(BASE_DIR, "data", "datasets")
MAX_CODE_RETRIES = 3      # PandasAgent: code-gen + execute attempts per question
CODE_EXEC_TIMEOUT = 10    # seconds; hard timeout for the sandboxed subprocess
MAX_PLANNER_ITERS = 4     # PlannerAgent: cap on how many tools it'll try per question
