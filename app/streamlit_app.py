"""Streamlit chat UI for the RAG agent.

Run from the project root with:
    streamlit run app/streamlit_app.py
"""
import os
import sys

# streamlit adds this script's own directory to sys.path, not the project
# root, so the project root needs to be added explicitly here.
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

import streamlit as st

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

st.set_page_config(page_title="RAG Agent Chat", page_icon="🤖", layout="centered")

st.title("🤖 RAG Agent Chat")
st.markdown("Chat with the RAG-based AI agent")


@st.cache_resource
def load_agent():
    with st.spinner("🚀 Loading AI model..."):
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
    return agent


def render_steps(steps, level=0):
    """Render the planner's full step-by-step trace: each step's agent,
    action, exact input, and exact output. A pandas "tool_call" step's
    output carries its own nested per-retry steps (see PandasAgent.answer()
    / PandasTool.run()), which get rendered indented underneath it. Uses
    plain containers rather than nested st.expander, since Streamlit
    doesn't allow expanders inside expanders."""
    indent = "&nbsp;&nbsp;&nbsp;&nbsp;" * level
    for i, step in enumerate(steps, 1):
        st.markdown(f"{indent}**Step {i} — `{step.get('agent')}` → `{step.get('action')}`**", unsafe_allow_html=True)
        st.caption(f"{indent}Input".replace("&nbsp;", " "))
        st.json(step.get("input"), expanded=False)
        output = step.get("output")
        st.caption(f"{indent}Output".replace("&nbsp;", " "))
        st.json(output, expanded=False)
        nested = output.get("steps") if isinstance(output, dict) else None
        if nested:
            st.markdown(f"{indent}*nested steps from `{step.get('agent')}`'s own retry loop:*", unsafe_allow_html=True)
            render_steps(nested, level=level + 1)
        st.markdown("---")


agent = load_agent()
st.success("✅ Agent ready!")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("route"):
            st.caption(f"🛠️ route: `{message['route']}`")
        if message.get("steps"):
            with st.expander(f"🧩 Full step-by-step trace ({len(message['steps'])} top-level steps)"):
                render_steps(message["steps"])

if question := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Prior turns only (role/content), excluding the user message just
    # appended above — that one is passed separately as `question`. This is
    # what gives the chat real multi-turn memory instead of a fresh chat
    # every query.
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[:-1]
    ]

    with st.chat_message("assistant"):
        with st.spinner("🤔 Thinking..."):
            result = agent.answer(question, history=history, return_sources=True)
        response = result["answer"]
        route = result["route"]
        steps = result["steps"]

        st.markdown(response)
        st.caption(f"🛠️ route: `{route}`")
        with st.expander(f"🧩 Full step-by-step trace ({len(steps)} top-level steps)"):
            render_steps(steps)

    st.session_state.messages.append({
        "role": "assistant",
        "content": response,
        "route": route,
        "steps": steps,
    })

with st.sidebar:
    st.header("ℹ️ Info")
    st.write(f"**Messages in chat:** {len(st.session_state.messages)}")

    if st.button("🗑️ Clear history"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown("""
    ### How it works
    1. Ask a question
    2. The planner routes it to RAG, the pandas data agent, or answers directly
    3. It generates an answer grounded in the retrieved context or computed data

    ### Stack
    - 🧠 Phi-4-mini-instruct | TinyLlama 1.1B
    - 🔍 Hybrid RAG (Qdrant dense + BM25 sparse + cross-encoder rerank)
    - 🐼 Pandas code agent (sandboxed exec, retries on error)
    """)
