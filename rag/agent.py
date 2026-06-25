from typing import Any, Dict, List, Optional

from rag.personalization import MLInterface
from rag.prompts import build_messages
from rag.retriever import format_sources, load_vectorstore, retrieve_context


class EnhancedRAGAgent:
    """RAG agent with optional ML-based user-profile personalization and
    multi-turn conversation support.

    The agent itself is stateless: callers own and pass in `history` (the
    prior turns of the conversation) on every call, and persist the updated
    history themselves afterwards. This keeps the same agent instance usable
    across the CLI, API, and Streamlit, each managing history however suits
    that context (a local list, a per-conversation_id store, st.session_state).
    """

    def __init__(
        self,
        llm,
        enable_ml_context: bool = True,
        mlruns_path: Optional[str] = None,
        run_id: Optional[str] = None,
    ):
        self.llm = llm
        self.vectorstore = load_vectorstore()
        self.ml_interface = MLInterface(
            enable_ml_context=enable_ml_context,
            mlruns_path=mlruns_path,
            run_id=run_id,
        )

    @property
    def enricher(self):
        return self.ml_interface.enricher

    @property
    def enable_ml_context(self):
        return self.ml_interface.enable_ml_context

    def run(
        self,
        question: str,
        user_profile: Optional[Dict] = None,
        history: Optional[List[Dict[str, str]]] = None,
        return_sources: bool = False,
    ):
        """Standard entry point for the CLI / API."""
        return self.answer(question, user_profile=user_profile, history=history, return_sources=return_sources)

    def answer(
        self,
        question: str,
        user_profile: Optional[Dict] = None,
        history: Optional[List[Dict[str, str]]] = None,
        return_sources: bool = False,
    ):
        """Generate an answer via RAG, optionally personalized with ML
        context and continuing a prior multi-turn conversation.

        `history` is the list of prior {"role", "content"} turns (NOT
        including the current question) — pass the conversation so far to
        get continuity; omit it (or pass []) to start a fresh chat.

        If return_sources=True, returns a dict instead of a plain string:
            {
                "answer": str,
                "sources": [...],          # retrieved chunks, see rag.retriever.format_sources
                "prompt": list[dict],      # the exact chat-messages list sent to the LLM
            }
        Defaults to False so callers expecting a plain string keep working
        unchanged.
        """
        docs = retrieve_context(self.vectorstore, question, k=3)
        sources = format_sources(docs)

        ml_context_str = None
        if user_profile and self.enable_ml_context:
            ml_context_str = self.ml_interface.generate_context_string(user_profile)

        messages = build_messages(
            question,
            context_docs=docs,
            history=history,
            ml_context_str=ml_context_str,
        )
        result = self.llm.generate(messages=messages, max_new_tokens=700)

        if not return_sources:
            return result

        return {
            "answer": result,
            "sources": sources,
            "prompt": messages,
        }
