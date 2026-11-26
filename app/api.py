"""FastAPI entry point.

Run from the project root with:
    uvicorn app.api:app --reload --port 8001

Endpoints:
    POST /ask                         planner-routed answer (RAG / pandas / direct)
    POST /conversations/{id}/reset    drop a conversation's stored history
    GET  /health                      liveness, model, datasets, corpus size
    GET|POST /datasets                CSVs the pandas agent can be pointed at
    DELETE /datasets/{name}
    POST /agents/pandas/solve         one dataset question -> code + printed output
    POST /agents/pandas/batch         the same, for a list of questions
    POST /agents/rag/answer           answer with RAG, no routing decision
    POST /agents/rag/retrieve         retrieval only, ranked chunks + scores
    GET  /agents/rag/config           retrieval knobs + what is indexed

The /agents/* endpoints exist so a caller can drive one agent directly,
bypassing the planner's routing -- which is what an evaluator needs, since a
routing mistake would otherwise be scored as an agent failure. See
switch-pandas-benchmark for the pandas side.
"""
import json
import os
import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agents.pandas_agent import PandasAgent
from agents.planner import PlannerAgent
from core.config import (
    BM25_K,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CODE_EXEC_TIMEOUT,
    DATASETS_DIR,
    DEFAULT_MLFLOW_RUN_ID,
    DENSE_K,
    DOCSTORE_PATH,
    EMBEDDING_MODEL,
    ENSEMBLE_WEIGHTS,
    LLM_REPO_ID,
    LLM_GGUF_FILENAME,
    LLM_CTX_SIZE,
    LLM_GPU_LAYERS,
    LLM_CHAT_FORMAT,
    LLM_CLAMP_CTX,
    LLM_MAX_NEW_TOKENS,
    LLM_TEMPERATURE,
    LLM_TOP_P,
    MAX_CODE_RETRIES,
    MLRUNS_DIR,
    QDRANT_COLLECTION_NAME,
    RAG_SIMILARITY_THRESHOLD,
    RERANK_TOP_N,
    RERANKER_MODEL,
)
from app.json_safe import SafeJSONResponse
from llm.loader import LocalLLM
from rag.agent import DEFAULT_ANSWER_TOP_K, EnhancedRAGAgent
from rag.retriever import get_corpus_size, retrieve_context

app = FastAPI(default_response_class=SafeJSONResponse)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

llm = LocalLLM(
    repo_id=LLM_REPO_ID,
    filename=LLM_GGUF_FILENAME,
    n_ctx=LLM_CTX_SIZE,
    n_gpu_layers=LLM_GPU_LAYERS,
    chat_format=LLM_CHAT_FORMAT,
    clamp_ctx=LLM_CLAMP_CTX,
    max_new_tokens=LLM_MAX_NEW_TOKENS,
    temperature=LLM_TEMPERATURE,
    top_p=LLM_TOP_P,
)
rag_agent = EnhancedRAGAgent(
    llm,
    enable_ml_context=True,
    mlruns_path=MLRUNS_DIR,
    run_id=DEFAULT_MLFLOW_RUN_ID,
)
pandas_agent = PandasAgent(llm)
agent = PlannerAgent(
    llm,
    rag_agent=rag_agent,
    pandas_agent=pandas_agent,
    dataset_summary=pandas_agent.dataset_summary(),
)

# Per-conversation chat history, in memory. Pass the same `conversation_id`
# on every /ask call to keep a multi-turn conversation going; omit it to get
# a one-off, history-free answer. This is per-process only — restarting the
# server clears all conversations. Swap for a real store (Redis, DB) if
# persistence across restarts / multiple workers is needed.
_conversations: Dict[str, List[Dict[str, str]]] = {}


class Query(BaseModel):
    question: str
    conversation_id: Optional[str] = None
    user_profile: Optional[Dict[str, Any]] = None


@app.post("/ask")
async def ask(request: Request):
    """Answer a question via RAG, optionally personalized with a user profile
    and continuing a multi-turn conversation.

    Accepts the raw JSON payload for flexibility (question/text + optional
    conversation_id + user_profile). Returns the answer, the retrieved source
    chunks, and the exact chat-messages prompt sent to the LLM.
    """
    try:
        data = await request.json()
        print(f"📥 Received payload: {data}")
    except Exception as e:
        # NOTE: `return {...}, 400` looks like a Flask-style (body, status)
        # tuple but FastAPI doesn't special-case that -- it JSON-serializes
        # the whole tuple as the body and still responds 200. HTTPException
        # is the actual way to set a non-200 status.
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {e}")

    question = data.get("question") or data.get("text")
    user_profile = data.get("user_profile")
    conversation_id = data.get("conversation_id")

    if not question:
        raise HTTPException(status_code=422, detail="Missing 'question' or 'text' field")

    print(f"👤 User Profile: {user_profile is not None}")
    print(f"💬 Conversation: {conversation_id!r}")

    history = _conversations.get(conversation_id) if conversation_id is not None else None

    try:
        result = agent.run(question, user_profile=user_profile, history=history, return_sources=True)
    except Exception as e:
        print(f"🔥 Agent failed: {e}")
        raise HTTPException(status_code=500, detail="The agent failed to produce an answer.")
    answer = result["answer"]
    sources = result["sources"]

    if conversation_id is not None:
        _conversations[conversation_id] = (history or []) + [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]

    print(f"🛠️ Route: {result['route']}")
    print("🤖 Agent Answer:\n", answer[:100] + "..." if len(answer) > 100 else answer)
    print(f"📚 Retrieved {len(sources)} source chunk(s)")

    return {
        "answer": answer,
        "sources": sources,
        "route": result["route"],
        # Full step-by-step trace (route -> tool_call -> judge, etc.), each
        # with its exact input and output -- see PlannerAgent._package().
        # "prompt"/"code" are kept too as quick-access shortcuts to what's
        # already inside `steps`.
        "steps": result["steps"],
        "prompt": result["prompt"],
        "code": result.get("code"),
        "ml_context_used": bool((result.get("ml") or {}).get("ok")),
        "ml_context": result.get("ml"),
    }


@app.post("/conversations/{conversation_id}/reset")
def reset_conversation(conversation_id: str):
    """Drop stored history for a conversation_id so the next /ask starts a
    genuinely new chat instead of continuing the old one."""
    _conversations.pop(conversation_id, None)
    return {"status": "ok"}


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "ml_enricher_available": agent.enricher is not None,
        "model": MODEL_NAME,
        "datasets": [d["name"] for d in list_datasets()["datasets"]],
        "allow_local_paths": ALLOW_LOCAL_PATHS,
        "corpus_size": get_corpus_size(),
    }

# ===========================================================================
# Dataset registry + benchmark endpoints
# ===========================================================================
# The pandas agent normally answers over whatever CSVs sit in DATASETS_DIR.
# An external evaluator (switch-pandas-benchmark) needs to point it at its own
# CSV and read back the code and the exact output, task by task. Everything
# below serves that, without changing how /ask behaves: a dataset registered
# here is NOT added to DATASETS_DIR, so the planner's router prompt and
# `dataset_summary()` stay exactly as they were.

# Caller-registered CSVs: alias -> absolute path (anywhere on disk).
_registered_datasets: Dict[str, str] = {}

# One PandasAgent per (directory, retries, timeout). The agent is a thin
# wrapper around the LLM plus a schema cache, so this is cheap -- and it keeps
# the module-level `pandas_agent` (the one the planner uses) untouched.
_pandas_agents: Dict[tuple, PandasAgent] = {}

# llama.cpp holds one model; serialise generation so two callers cannot be
# inside it at once.
_llm_lock = threading.Lock()

# May a caller name a CSV by its path on this machine? Off means only
# DATASETS_DIR entries and aliases registered through POST /datasets.
ALLOW_LOCAL_PATHS = os.environ.get("ALLOW_LOCAL_PATHS", "1").lower() not in ("0", "false", "no")
UPLOAD_DIR = os.environ.get("SWITCH_UPLOAD_DIR", os.path.join(DATASETS_DIR, "..", "uploads"))
MODEL_NAME = f"{LLM_REPO_ID}/{LLM_GGUF_FILENAME}"


def _resolve_dataset(ref: Optional[str]) -> tuple:
    """Resolve a dataset reference to (alias, absolute path).

    Accepts a registered alias, a filename inside DATASETS_DIR, or a path on
    this machine when ALLOW_LOCAL_PATHS is on. `None` means the agent's own
    default (the first CSV in DATASETS_DIR).
    """
    if not ref:
        default = pandas_agent._default_dataset()
        if default is None:
            raise KeyError("no datasets available; register one with POST /datasets")
        return default, os.path.join(DATASETS_DIR, default)

    if ref in _registered_datasets:
        return ref, _registered_datasets[ref]

    in_dir = os.path.join(DATASETS_DIR, ref)
    if os.path.isfile(in_dir):
        return ref, in_dir

    if ALLOW_LOCAL_PATHS:
        path = os.path.abspath(os.path.expanduser(ref))
        if os.path.isfile(path):
            alias = os.path.basename(path)
            _registered_datasets.setdefault(alias, path)
            return alias, path

    known = sorted(set(pandas_agent.list_datasets()) | set(_registered_datasets))
    raise KeyError(f"unknown dataset: {ref!r}. known: {known}")


def _agent_for(path: str, max_retries: int, timeout: int) -> PandasAgent:
    key = (os.path.dirname(path), max_retries, timeout)
    if key not in _pandas_agents:
        _pandas_agents[key] = PandasAgent(
            llm, datasets_dir=os.path.dirname(path), max_retries=max_retries, timeout=timeout
        )
    return _pandas_agents[key]


def _dataset_info(alias: str, path: str) -> Dict[str, Any]:
    info: Dict[str, Any] = {"name": alias, "path": path}
    try:
        import pandas as pd

        df = pd.read_csv(path)
        info.update(rows=int(df.shape[0]), columns=int(df.shape[1]))
    except Exception as e:
        info["error"] = f"{type(e).__name__}: {e}"
    return info


class DatasetRequest(BaseModel):
    name: str
    path: Optional[str] = None
    csv: Optional[str] = None


class SolveRequest(BaseModel):
    """One dataset question for the pandas agent."""

    question: str
    task_id: Optional[str] = None
    dataset: Optional[str] = None
    max_attempts: int = MAX_CODE_RETRIES
    timeout: int = CODE_EXEC_TIMEOUT
    include_attempts: bool = False


class BatchRequest(BaseModel):
    questions: List[SolveRequest]
    dataset: Optional[str] = None
    max_attempts: int = MAX_CODE_RETRIES
    timeout: int = CODE_EXEC_TIMEOUT
    include_attempts: bool = False


@app.get("/datasets")
def list_datasets():
    """Every CSV the pandas agent can be pointed at: the ones in DATASETS_DIR
    plus anything registered through POST /datasets."""
    items = [_dataset_info(name, os.path.join(DATASETS_DIR, name))
             for name in pandas_agent.list_datasets()]
    items += [_dataset_info(alias, path) for alias, path in sorted(_registered_datasets.items())
              if alias not in {i["name"] for i in items}]
    return {"datasets": items, "datasets_dir": DATASETS_DIR,
            "allow_local_paths": ALLOW_LOCAL_PATHS}


@app.post("/datasets")
def register_dataset(req: DatasetRequest):
    """Make a CSV queryable under `name`, either by pointing at a path on this
    machine or by uploading the file's contents inline.

    Registering does not copy anything into DATASETS_DIR, so it does not change
    what /ask's planner believes it can answer.
    """
    if req.csv is None and not req.path:
        raise HTTPException(status_code=400, detail="pass either `path` or `csv`")

    if req.csv is not None:
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        path = os.path.abspath(os.path.join(UPLOAD_DIR, f"{req.name}.csv"))
        with open(path, "w", encoding="utf-8") as f:
            f.write(req.csv)
    else:
        path = os.path.abspath(os.path.expanduser(req.path))
        if not os.path.isfile(path):
            raise HTTPException(status_code=400, detail=f"no such CSV: {path}")

    _registered_datasets[req.name] = path
    _pandas_agents.clear()  # drop cached schema for a replaced file
    return {"ok": True, "dataset": _dataset_info(req.name, path)}


@app.delete("/datasets/{name}")
def unregister_dataset(name: str):
    _registered_datasets.pop(name, None)
    _pandas_agents.clear()
    return {"ok": True, "removed": name}


def _solve_one(req: SolveRequest, defaults: Optional[BatchRequest] = None) -> Dict[str, Any]:
    was_set = req.model_fields_set

    def pick(field: str):
        if field in was_set or defaults is None:
            return getattr(req, field)
        return getattr(defaults, field)

    dataset_ref = req.dataset or (defaults.dataset if defaults else None)
    max_attempts, timeout = pick("max_attempts"), pick("timeout")
    include_attempts = pick("include_attempts")

    try:
        alias, path = _resolve_dataset(dataset_ref)
    except KeyError as e:
        raise HTTPException(status_code=400, detail=str(e))

    started = time.perf_counter()
    try:
        with _llm_lock:
            out = _agent_for(path, max_attempts, timeout).answer(
                req.question, dataset_name=os.path.basename(path)
            )
    except Exception as e:
        return {
            "ok": False, "task_id": req.task_id, "question": req.question,
            "dataset": alias, "dataset_path": path, "code": None, "output": "",
            "answer": None, "result": None, "attempts": 0, "attempts_log": None,
            "model": MODEL_NAME,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
            "error": f"{type(e).__name__}: {e}",
        }

    steps = out.get("steps") or []
    return {
        "ok": bool(out.get("success")),
        "task_id": req.task_id,
        "question": req.question,
        "dataset": alias,
        "dataset_path": path,
        "code": out.get("code"),
        # `output` is the verbatim printed form -- compare against this.
        # `answer` is the user-facing string the rest of the app shows.
        "output": out.get("output") or "",
        "answer": out.get("answer"),
        "result": out.get("result"),
        "attempts": len(steps),
        "attempts_log": [
            {"attempt": s["attempt"],
             "code": s["output"]["extracted_code"],
             "error": s["output"]["error"]}
            for s in steps
        ] if include_attempts else None,
        "model": MODEL_NAME,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        "error": out.get("error") if not out.get("success") else None,
    }


@app.post("/agents/pandas/solve")
def pandas_solve(req: SolveRequest):
    """Write pandas for one question, run it, and return the code plus exactly
    what it printed.

    Code that never runs comes back with `ok: false` and the last error rather
    than a 500, so a caller scoring many questions gets a record for each one.
    """
    return _solve_one(req)


@app.post("/agents/pandas/batch")
def pandas_batch(req: BatchRequest):
    """The same, for a list of questions, answered in order."""
    started = time.perf_counter()
    results = [_solve_one(item, defaults=req) for item in req.questions]
    return {
        "ok": all(r["ok"] for r in results),
        "count": len(results),
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        "results": results,
    }

# ===========================================================================
# RAG endpoints
# ===========================================================================
# /ask reaches the RAG agent only when the planner's router picks it. These
# call it directly, which is what you want when measuring the RAG itself
# (a routing mistake would otherwise show up as a retrieval or generation
# failure) or when the caller already knows the question is a document one.
#
# /retrieve runs retrieval WITHOUT the LLM, so it is fast and returns the
# ranked chunks with their cross-encoder scores -- the raw material for
# recall@k, nDCG@k and threshold calibration.

# Retrieval touches one shared retriever over an on-disk Qdrant store, which
# is single-process (see qdrant_db/.lock). Serialise access rather than
# building a second client.
_retrieval_lock = threading.Lock()


@contextmanager
def _reranker_top_n(retriever, top_n: Optional[int]):
    """Temporarily widen (or narrow) the cross-encoder's cut-off.

    The reranker's `top_n` is fixed when the retriever is built, so a request
    for more chunks than RERANK_TOP_N would otherwise be silently truncated
    and a recall@10 would quietly be a recall@5. Building a second retriever
    is not an option -- the on-disk Qdrant store is single-process -- so the
    shared one is adjusted in place, under `_retrieval_lock`, and restored.
    """
    compressor = getattr(retriever, "base_compressor", None)
    previous = getattr(compressor, "top_n", None)
    changed = compressor is not None and top_n is not None and top_n != previous
    try:
        if changed:
            compressor.top_n = top_n
        yield
    finally:
        if changed:
            compressor.top_n = previous


def _chunk(content: str, metadata: dict, rank: int, include_content: bool = True) -> Dict[str, Any]:
    """One retrieved chunk, in the shape an evaluator needs.

    `content_sha1` is the stable identity: it is derived from the chunk's text,
    so it is unchanged by a re-ingest. `source` + `page` are the readable
    fallback. `chunk_id` is NOT stable -- ingestion mints a fresh UUID for every
    chunk on each `--recreate`.
    """
    metadata = metadata or {}
    source_path = metadata.get("source") or ""
    payload: Dict[str, Any] = {
        "rank": rank,
        "chunk_id": metadata.get("id"),
        # Stamped at ingest from the chunk's normalised text. Unlike chunk_id
        # it survives a --recreate, so an evaluator can match a retrieved chunk
        # against a gold label written before the index was last rebuilt.
        "content_sha1": metadata.get("content_sha1"),
        "source": os.path.basename(source_path),
        "source_path": source_path,
        "page": metadata.get("page"),
        "title": metadata.get("title"),
        "relevance_score": metadata.get("relevance_score"),
        "chars": len(content or ""),
    }
    if include_content:
        payload["content"] = content
    return payload


def _resolve_threshold(req) -> Optional[float]:
    """An explicit `"threshold": null` disables filtering; omitting the field
    keeps the configured RAG_SIMILARITY_THRESHOLD."""
    if "threshold" in req.model_fields_set:
        return req.threshold
    return RAG_SIMILARITY_THRESHOLD


class RetrieveRequest(BaseModel):
    question: str
    top_k: int = Field(RERANK_TOP_N, ge=1, le=50)
    threshold: Optional[float] = None
    include_content: bool = True


class RagAnswerRequest(BaseModel):
    question: str
    top_k: Optional[int] = Field(None, ge=1, le=50)
    user_profile: Optional[Dict[str, Any]] = None
    history: List[Dict[str, str]] = Field(default_factory=list)
    conversation_id: Optional[str] = None
    include_prompt: bool = False
    include_content: bool = True


@app.get("/agents/rag/config")
def rag_config():
    """The knobs that decide what retrieval does, plus what is indexed.

    Worth reading before interpreting any retrieval score: `answer_top_k` is
    how many chunks actually reach the LLM, and it is lower than
    `rerank_top_n`, so /agents/rag/answer sees fewer chunks than
    /agents/rag/retrieve returns by default.
    """
    return {
        "corpus_size": get_corpus_size(),
        "sources": _corpus_sources(),
        "collection": QDRANT_COLLECTION_NAME,
        "embedding_model": EMBEDDING_MODEL,
        "reranker_model": RERANKER_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "dense_k": DENSE_K,
        "bm25_k": BM25_K,
        "ensemble_weights": list(ENSEMBLE_WEIGHTS),
        "rerank_top_n": RERANK_TOP_N,
        "answer_top_k": DEFAULT_ANSWER_TOP_K,
        "similarity_threshold": RAG_SIMILARITY_THRESHOLD,
    }


_corpus_source_cache: Optional[List[Dict[str, Any]]] = None


def _corpus_sources() -> List[Dict[str, Any]]:
    """Chunk count per indexed file. The corpus is uneven -- one paper can
    dominate -- which matters when reading an aggregate retrieval score."""
    global _corpus_source_cache
    if _corpus_source_cache is None:
        counts: Dict[str, int] = {}
        try:
            with open(DOCSTORE_PATH, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    md = json.loads(line).get("metadata", {})
                    name = os.path.basename(md.get("source") or "?")
                    counts[name] = counts.get(name, 0) + 1
        except FileNotFoundError:
            return []
        _corpus_source_cache = [
            {"source": name, "chunks": n}
            for name, n in sorted(counts.items(), key=lambda kv: -kv[1])
        ]
    return _corpus_source_cache


@app.post("/agents/rag/retrieve")
def rag_retrieve(req: RetrieveRequest):
    """Retrieve only -- hybrid search, fusion and reranking, no LLM call.

    Returns the ranked chunks with their cross-encoder scores, both before
    and after the relevance threshold, so a caller can see what the threshold
    actually removed rather than just getting a shorter list.
    """
    threshold = _resolve_threshold(req)
    started = time.perf_counter()
    try:
        with _retrieval_lock, _reranker_top_n(rag_agent.vectorstore, req.top_k):
            # threshold=None here: filter below instead, so both counts are known.
            docs = retrieve_context(rag_agent.vectorstore, req.question,
                                    k=req.top_k, threshold=None)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"retrieval failed: {type(e).__name__}: {e}")

    def score(doc):
        return (doc.metadata or {}).get("relevance_score", float("-inf"))

    kept = docs if threshold is None else [d for d in docs if score(d) >= threshold]
    scores = [s for s in (score(d) for d in docs) if s != float("-inf")]

    return {
        "ok": True,
        "question": req.question,
        "top_k": req.top_k,
        "threshold": threshold,
        "retrieved": len(kept),
        "before_threshold": len(docs),
        "dropped_by_threshold": len(docs) - len(kept),
        "empty_context": len(kept) == 0,
        "score_range": {"min": min(scores), "max": max(scores)} if scores else None,
        "chunks": [_chunk(d.page_content, d.metadata, i, req.include_content)
                   for i, d in enumerate(kept, 1)],
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
    }


class ProfileRequest(BaseModel):
    """Questionnaire answers for one user.

    Accepted keys: the questionnaire ids ("red_meat"), the survey column
    names ("How often do you eat red meat (beef, lamb, pork)?"), or this
    app's short names ("diet"). Values may be an option id, its label or its
    code. Keys the agent does not use (age, gender, income) are ignored and
    reported back in `unmapped_keys`.
    """

    user_profile: Dict[str, Any]
    user_id: Optional[str] = None
    include_context: bool = True


@app.get("/personalization/questionnaire")
def personalization_questionnaire():
    """The questions to put to a user, with the options each one accepts."""
    questions = rag_agent.ml_interface.questionnaire()
    if questions is None:
        raise HTTPException(status_code=503,
                            detail=f"personalization is unavailable: {rag_agent.ml_interface.load_error}")
    return questions


@app.get("/personalization/clusters")
def personalization_clusters():
    """Every dietary group that can be assigned, with the card that gets
    appended to the prompt for it."""
    return {
        "ok": True,
        "enabled": rag_agent.ml_interface.source is not None,
        "error": rag_agent.ml_interface.load_error,
        "bundle": rag_agent.ml_interface.status(),
        "clusters": rag_agent.ml_interface.clusters(),
    }


@app.post("/personalization/classify")
def personalization_classify(req: ProfileRequest):
    """Assign a user to a group without answering a question.

    The same call /ask makes internally, exposed on its own so a caller can
    see the group, how sure the model is, and exactly what text that adds to
    the prompt -- before spending an LLM call on it.
    """
    if rag_agent.ml_interface.source is None:
        raise HTTPException(status_code=503,
                            detail=f"personalization is unavailable: {rag_agent.ml_interface.load_error}")
    started = time.perf_counter()
    result = rag_agent.ml_interface.enrich(req.user_profile, user_id=req.user_id)
    return {
        **result.to_dict(),
        "cluster_description": result.cluster_description,
        "drivers": result.drivers,
        "prompt_block": result.context if req.include_context else None,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
    }


@app.post("/agents/rag/answer")
def rag_answer(req: RagAnswerRequest):
    """Answer a question with RAG, bypassing the planner's routing.

    Same agent, same prompt and same retrieval that /ask uses when it routes
    to "rag" -- only the routing decision is skipped. Pass `conversation_id`
    to share history with /ask, or `history` to supply turns directly.
    """
    history = req.history or None
    if req.conversation_id is not None and not history:
        history = _conversations.get(req.conversation_id)

    started = time.perf_counter()
    try:
        with _retrieval_lock, _reranker_top_n(rag_agent.vectorstore, req.top_k):
            with _llm_lock:
                out = rag_agent.answer(
                    req.question,
                    user_profile=req.user_profile,
                    history=history,
                    return_sources=True,
                    top_k=req.top_k,
                )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"rag agent failed: {type(e).__name__}: {e}")

    if req.conversation_id is not None:
        _conversations[req.conversation_id] = (history or []) + [
            {"role": "user", "content": req.question},
            {"role": "assistant", "content": out["answer"]},
        ]

    sources = out.get("sources") or []
    return {
        "ok": True,
        "question": req.question,
        "answer": out["answer"],
        "chunks": [_chunk(s.get("content", ""), s.get("metadata", {}), i, req.include_content)
                   for i, s in enumerate(sources, 1)],
        "retrieved": len(sources),
        "empty_context": len(sources) == 0,
        "top_k": req.top_k or DEFAULT_ANSWER_TOP_K,
        # True only when a group was assigned and its card reached the prompt,
        # not merely because a profile was supplied.
        "ml_context_used": bool((out.get("ml") or {}).get("ok")),
        "ml_context": out.get("ml"),
        "prompt": out.get("prompt") if req.include_prompt else None,
        "model": MODEL_NAME,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
    }
