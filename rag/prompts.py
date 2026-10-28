"""Single source of truth for how prompts are built for the LLM.

Every call site (CLI, API, Streamlit) goes through `build_messages()`, which
always produces a chat-messages list — one consistent shape and wording,
whether or not a user profile / personalization context is present, and
whether or not this is the first turn of a conversation or a continuation.
"""
from typing import Dict, List, Optional

from core.config import MAX_HISTORY_MESSAGES

SYSTEM_PROMPT = """You are a scientific assistant specialized in nutrition, obesity, type 2 diabetes, and sustainable diets.

Answer the user's questions using the context provided with each question when it is relevant. If the context does not contain the answer, say you don't know rather than making things up. Keep answers concise, clear, and grounded in evidence."""

PERSONALIZATION_NOTE = """

The user belongs to the dietary group described below, assigned from their questionnaire answers. Tailor your advice to this group: build on what they already do, suggest changes they are likely to accept, and prefer the changes listed as cutting their emissions most. Never invent facts about them beyond what is given here, and do not mention the group, the cluster, the probability or the index in your answer -- speak to the person, not about their category.
{ml_context}"""


def _build_user_turn(question: str, context_docs: list) -> str:
    """Combine the retrieved RAG chunks with the question into one user turn."""
    if not context_docs:
        return question
    context_str = "\n\n".join(f"- {d.page_content}" for d in context_docs)
    return f"Context:\n{context_str}\n\nQuestion: {question}"


def build_messages(
    question: str,
    context_docs: Optional[list] = None,
    history: Optional[List[Dict[str, str]]] = None,
    ml_context_str: Optional[str] = None,
    max_history_messages: int = MAX_HISTORY_MESSAGES,
) -> List[Dict[str, str]]:
    """Build the full chat-messages list sent to the LLM for one turn.

    - One system message: base persona, plus an optional personalization
      block if `ml_context_str` is provided.
    - The trailing slice of prior conversation turns (`history`), each a
      plain {"role", "content"} dict — capped to `max_history_messages` so
      the context window doesn't grow unbounded.
    - The current user turn: the question with its retrieved RAG context
      (if any) folded in.

    `history` holds only prior turns; the current question is passed
    separately and appended last. Callers own and persist `history` across
    calls — this function (and the agent) stay stateless.
    """
    system_content = SYSTEM_PROMPT
    if ml_context_str:
        system_content += PERSONALIZATION_NOTE.format(ml_context=ml_context_str)

    messages: List[Dict[str, str]] = [{"role": "system", "content": system_content}]

    if history:
        messages.extend(history[-max_history_messages:])

    messages.append({"role": "user", "content": _build_user_turn(question, context_docs or [])})
    return messages


def format_prompt_for_display(messages: List[Dict[str, str]]) -> str:
    """Render a chat-messages list as a single readable string, for showing
    exactly what was sent to the LLM (API responses, CLI, Streamlit UI)."""
    return "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in messages)
