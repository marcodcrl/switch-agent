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
RAG_SIMILARITY_THRESHOLD = 0.0

# ---------------- LLM (llama.cpp GGUF, auto-downloaded from HF) ----------------
# The deployed model. Every value in this block is chosen for it, so changing
# one of these means revisiting the rest.
#
# Environment-overridable on purpose: editing this file on a server means the
# next `git pull` either clobbers the edit or conflicts with it. That is not
# hypothetical -- a pull silently put TinyLlama back under a config tuned for
# Gemma, and the symptoms (a 2048-token window, a llama-2 chat template,
# prompts that no longer fit) all looked like bugs in the code.
LLM_REPO_ID = os.environ.get("LLM_REPO_ID", "unsloth/gemma-4-31B-it-GGUF")
LLM_GGUF_FILENAME = os.environ.get("LLM_GGUF_FILENAME", "gemma-4-31B-it-Q8_0.gguf")

# This model reports gemma4.context_length = 262144. llama.cpp's own
# n_ctx_train() returns 0 for the gemma4 architecture, which is why the
# context has to be read from GGUF metadata -- see llm/loader._trained_ctx.
# The window costs KV cache, so this is a working figure rather than the
# maximum; raise it if long documents get truncated and the GPU has room.
LLM_CTX_SIZE = int(os.environ.get("LLM_CTX_SIZE", 8192))

# Clamp n_ctx down to the trained context read from the GGUF. Safe to leave
# on: metadata gives 262144 for this model, well above LLM_CTX_SIZE, so the
# clamp never fires. It exists for a model that reports a smaller window --
# running past it degrades the output instead of raising.
LLM_CLAMP_CTX = os.environ.get("LLM_CLAMP_CTX", "1") not in ("0", "false", "False")

# The chat template. None = use the one inside the GGUF, which is correct
# here: the file carries a template and llama-cpp-python resolves it as
# "chat_template.default".
#
# Do NOT name "gemma". That swaps in llama-cpp-python's own built-in Gemma
# template, whose <start_of_turn>/<end_of_turn> markers are not special
# tokens in this tokenizer. They then reach the model as ordinary words, it
# sees a document rather than a conversation, and it echoes the prompt back
# instead of answering.
LLM_CHAT_FORMAT = os.environ.get("LLM_CHAT_FORMAT") or None

# Greedy decoding: code generation has one right answer, and sampling noise on
# a 1.1B model mostly buys wrong column names.
LLM_TEMPERATURE = 0.0
LLM_TOP_P = 0.9

# Reply budget. Prompt + this must stay under LLM_CTX_SIZE.
LLM_MAX_NEW_TOKENS = 256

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

# ---------------- Personalization (switchquest-xai) ----------------
# The dietary clustering lives in switchquest-xai, which writes an "agent
# bundle" (classifier, questionnaire, one card per cluster). switch-agent
# reads that bundle rather than re-implementing the model: the code that
# trains it also prepares the input for it, which is what the local copy got
# wrong (it skipped feature scaling and so mispredicted the group).
#
# switchquest-xai is vendored as a git submodule, so a clone of this
# repository carries the exact revision of the clustering code it was built
# against. Nothing to pip install:
#
#     git clone --recurse-submodules <this repo>
#     git submodule update --init          # on an existing clone
#
# Both paths below default into the submodule, so the defaults are right once
# it is checked out. The environment variables override them for a bundle or
# a checkout kept elsewhere.
SWITCHQUEST_DIR = os.path.join(BASE_DIR, "switchquest-xai")

# Added to sys.path before importing switchquest, so no installation step is
# needed. An installed copy, if there is one, wins.
SWITCHQUEST_PATH = os.environ.get("SWITCHQUEST_PATH") or SWITCHQUEST_DIR

# The agent bundle: classifier, questionnaire and one card per cluster,
# written by switchquest-xai's scripts/run_pipeline.py. Without a usable one
# personalization stays off and /ask says why.
SWITCHQUEST_BUNDLE = os.environ.get("SWITCHQUEST_BUNDLE") or os.path.join(
    SWITCHQUEST_DIR, "outputs", "latest", "agent_bundle"
)

# Include the cluster's emission-reduction scenarios in the prompt. They are
# the most actionable part of a card, at a few extra lines of context.
PERSONALIZATION_INCLUDE_LEVERS = True

# How many SHAP drivers ("answers that place them in this group") to show.
PERSONALIZATION_MAX_DRIVERS = 3

# Cap on the group block, in characters. The full block -- group, the user's own
# answers including what they eat (core/prompt_user_fields.yaml), the SWITCH
# reference diet (core/reference_diets.yaml), group card, levers, emission index
# and drivers -- runs to ~4,000-5,000 chars (~1,200 tokens). With LLM_CTX_SIZE at
# 8192 that fits beside the retrieved passages and the reply budget, so the cap
# only trims an unusually long block; the least important sections are dropped
# first. 0 disables it.
PERSONALIZATION_MAX_CHARS = 6000

# ---------------- Tool-using agents (pandas code agent + planner) ----------------
# Fixed dataset(s) the pandas agent is allowed to query. Drop .csv files here.
DATASETS_DIR = os.path.join(BASE_DIR, "data", "datasets")
MAX_CODE_RETRIES = 3      # PandasAgent: code-gen + execute attempts per question
                          # NOTE: callers may override per-request (the benchmark
                          # sends max_attempts explicitly), so this is a default,
                          # not a ceiling.

# ---------------- Schema summary fed to the pandas agent ----------------
# The schema is the single biggest part of the pandas prompt. `df.head(n).to_string()`
# pads every cell to the widest column, which on a 37-column survey produced
# 8.3k characters of mostly whitespace -- more than a 2k-context model can hold
# alongside the question. One line per column with a couple of example values
# says more in a fifth of the space.
SCHEMA_SAMPLE_VALUES = 2   # distinct example values shown per column
SCHEMA_CELL_CHARS = 30     # each example value truncated to this many chars
CODE_EXEC_TIMEOUT = 10    # seconds; hard timeout for the sandboxed subprocess
MAX_PLANNER_ITERS = 4     # PlannerAgent: cap on how many tools it'll try per question
