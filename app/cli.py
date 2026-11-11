"""Interactive REPL for the RAG agent.

Run from the project root with:
    python -m app.cli
"""
import os
import sys

os.environ["TORCHVISION_SKIP_IMAGES"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
torch.set_num_threads(1)

# Allow running this file directly (`python app/cli.py`) as well as via
# `python -m app.cli` by ensuring the project root is on sys.path.
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

from agents.pandas_agent import PandasAgent
from agents.planner import PlannerAgent
from core.config import (
    DEFAULT_MLFLOW_RUN_ID,
    LLM_REPO_ID,
    LLM_GGUF_FILENAME,
    LLM_CTX_SIZE,
    LLM_GPU_LAYERS,
    LLM_CHAT_FORMAT,
    LLM_CLAMP_CTX,
    LLM_MAX_NEW_TOKENS,
    LLM_TEMPERATURE,
    LLM_TOP_P,
    MLRUNS_DIR,
)
from llm.loader import LocalLLM
from rag.agent import EnhancedRAGAgent
from agents.prompts import format_steps_for_display
from rag.retriever import get_corpus_size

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

try:
    count = get_corpus_size()
    print(f"📊 Chunks in DB: {count}")
except Exception as e:
    print(f"⚠️ Could not verify DB: {e}")

if __name__ == "__main__":
    print("Agent ready. Type 'exit'/'quit' to close, or 'new' to start a fresh conversation.")
    history = []
    while True:
        try:
            q = input(">>> ")
            if q.lower() in ["exit", "quit"]:
                print("Exiting...")
                break
            if q.lower() == "new":
                history = []
                print("🆕 Started a new conversation.\n")
                continue

            result = agent.answer(q, history=history, return_sources=True)
            answer = result["answer"]

            print(f"\n--- ROUTE: {result['route']} ---")
            print("\n--- STEPS (every agent's exact input/output, step by step) ---")
            print(format_steps_for_display(result["steps"]))
            print("\n--- ANSWER ---")
            print(answer)
            print("\n----------------\n")

            history.append({"role": "user", "content": q})
            history.append({"role": "assistant", "content": answer})

        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            # A single bad question (LLM error, retrieval failure, etc.)
            # shouldn't kill the whole REPL session -- report it and let
            # the user keep going.
            print(f"Error: {e}")
