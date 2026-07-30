"""FastAPI entry point.

Run from the project root with:
    uvicorn app.api:app --reload --port 8001
"""
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agents.pandas_agent import PandasAgent
from agents.planner import PlannerAgent
from core.config import (
    DEFAULT_MLFLOW_RUN_ID,
    LLM_REPO_ID,
    LLM_GGUF_FILENAME,
    LLM_CTX_SIZE,
    LLM_GPU_LAYERS,
    MLRUNS_DIR,
)
from llm.loader import LocalLLM
from rag.agent import EnhancedRAGAgent

app = FastAPI()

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
        "ml_context_used": user_profile is not None,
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
    }
