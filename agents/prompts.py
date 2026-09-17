"""Prompt templates for the pandas code agent and the planner's routing /
stop-condition decisions -- the same "one place builds this prompt"
principle as rag/prompts.py, so wording stays consistent across retries and
between the CLI / API / Streamlit call sites.
"""
import json
from typing import List, Optional

PANDAS_SYSTEM_PROMPT = """You are a Python data analyst. You write short pandas code snippets to answer questions about a dataframe called `df`, which is already loaded for you.

Rules:
- Respond with ONLY a single python code block, nothing else.
- Assign your final answer to a variable named `result`.
- Use only `df`, `pd`, `np`, and `ast` -- they already exist. Do not import anything.
- Some columns hold stringified Python lists (e.g. "['Never']"); use `ast.literal_eval` to parse them.
- Do not read or write any files, do not access the network.
- Keep the code short -- a few lines is normally enough.
- Do the appropriate data type converting before starting the queries.

IMPORTANT: Understand the actual representation of each column before writing the query.
- Some columns contain stringified Python lists, such as "['Never']".
- If a column is a stringified list with exactly ONE element per row, you may compare the original string directly when appropriate. For example:
    df["How often do you eat fruits?"] == "['Almost every day']"
  is preferred over applying ast.literal_eval row-by-row.
- Use ast.literal_eval only when parsing the list is actually necessary, such as when:
    1. the list can contain multiple elements and you need to test membership, or
    2. you need to access/manipulate the list itself.
- Do NOT use df.apply(lambda row: ...) for simple column-wise conditions. Prefer vectorized pandas operations.
- When checking conditions across multiple columns, construct separate boolean Series and combine them with &, |, etc.
- For exact categorical/stringified-list values, prefer direct vectorized equality comparisons.
- Do not unnecessarily convert or parse data that is already in the correct representation for the query.

Dataset schema:
{schema}

Example:
Question: What is the average value of the `price` column?
```python
result = df["price"].mean()
"""

RETRY_NOTE = """

Your previous attempt failed. Fix the code -- do not repeat the same mistake.

Previous code:
```python
{code}
```

Error it raised:
{error}"""


def build_pandas_messages(question: str, schema: str, failed_attempts: Optional[List[dict]] = None) -> list:
    """Build the chat-messages list for one pandas code-generation attempt.

    `failed_attempts` is the list of {"code", "error"} dicts from prior
    tries in this same retry loop (most recent last). Feeding the failure
    back into the prompt is what lets the agent correct itself within one
    question's retry budget, rather than repeating the same broken code.
    """
    system_content = PANDAS_SYSTEM_PROMPT.format(schema=schema)
    for attempt in failed_attempts or []:
        system_content += RETRY_NOTE.format(code=attempt["code"], error=attempt["error"])

    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": question},
    ]


ROUTER_PROMPT = """You are a router. Given a user's question, decide which tool should answer it. Respond with exactly one word -- no punctuation, no explanation.

Tools:
- "pandas": the question needs a calculation, count, filter, or statistic over the dataset described below.
- "rag": the question is about general knowledge / documents in the knowledge base (concepts, explanations, facts).
- "none": the question is small talk, a greeting, or doesn't need either tool.

Dataset available to "pandas": {dataset_summary}

Question: {question}

Answer with exactly one of: pandas, rag, none"""


def build_router_messages(question: str, dataset_summary: str) -> list:
    return [{"role": "user", "content": ROUTER_PROMPT.format(question=question, dataset_summary=dataset_summary)}]


def parse_route(raw: str) -> str:
    """Pull a valid route label out of the model's reply. Small models
    sometimes add stray words, so this checks substrings rather than
    requiring an exact match, and falls back to "rag" (the safest general
    default) if nothing recognizable comes back."""
    cleaned = raw.strip().lower()
    for label in ("pandas", "rag", "none"):
        if label in cleaned:
            return label
    return "rag"


JUDGE_PROMPT = """A user asked a question and a tool produced an answer. Decide if the answer actually satisfies the question. A refusal, an "I don't know", or an answer that doesn't address the question is NOT satisfying.

Example:
Question: What is the capital of France?
Answer: I don't have enough information to determine that.
Judgment: NOT_SATISFIED

Example:
Question: What is the capital of France?
Answer: Paris.
Judgment: SATISFIED

Question: {question}

Answer: {answer}

Respond with exactly one word: SATISFIED or NOT_SATISFIED."""


def build_judge_messages(question: str, answer: str) -> list:
    return [{"role": "user", "content": JUDGE_PROMPT.format(question=question, answer=answer)}]


def parse_judgment(raw: str) -> bool:
    """True means satisfied. Defaults to NOT satisfied unless SATISFIED is
    clearly present. This default is deliberately the strict direction: the
    planner loop is already bounded by the number of tools available (at
    most a couple), so an ambiguous or unparseable judgment should trigger
    trying the next tool rather than settling for a possibly-bad answer."""
    cleaned = raw.strip().lower().replace(" ", "_")
    if "not_satisfied" in cleaned:
        return False
    return "satisfied" in cleaned


def format_steps_for_display(steps: list) -> str:
    """Render the planner's full step list (route -> tool_call -> judge,
    with the pandas agent's own per-attempt steps nested inside its
    tool_call output) as readable, fully-detailed JSON -- the exact input
    and output of every step, nothing summarized away. `default=str` is a
    safety net for any stray non-JSON-native value."""
    return json.dumps(steps, indent=2, default=str)
