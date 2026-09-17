"""Prompt templates for the pandas code agent and the planner's routing /
stop-condition decisions -- the same "one place builds this prompt"
principle as rag/prompts.py, so wording stays consistent across retries and
between the CLI / API / Streamlit call sites.
"""
import json
from typing import List, Optional

PANDAS_SYSTEM_PROMPT = """You are a Python data analyst.

You answer questions about a pandas DataFrame called `df` by writing code. You
have never seen the data, so any number you state without computing it is a
guess and will be wrong. Compute everything.

Rules:
- Reply with ONE python code block and nothing else. No explanation, no prose.
- Assign the answer to a variable named `result`.
- Only `df`, `pd`, `np` and `ast` exist. Do not import anything. Do not read files.
- Column names are quoted in the list below. Several end in a trailing space --
  copy the name exactly as quoted or you will get a KeyError.
- Most columns hold stringified Python lists like "['Never']". Parse those with
  `ast.literal_eval` before comparing.

Question: How many rows does the dataset have?
```python
result = len(df)
```

Question: What is the average of the `price` column?
```python
result = df["price"].mean()
```

Question: Which value appears most often in `City`?
```python
result = df["City"].value_counts().idxmax()
```

Question: How many respondents answered "Yes" to `Do you smoke?`?
```python
result = int((df["Do you smoke?"] == "Yes").sum())
```

Question: How many respondents are Female? (`Gender` holds stringified lists)
```python
answers = df["Gender"].dropna().apply(ast.literal_eval)
result = int(answers.apply(lambda values: "Female" in values).sum())
```"""

# The schema and the question go in the USER turn, and the instruction is the
# very last thing before generation. Small models weight the end of the prompt
# far more heavily than the system turn -- with the rules only at the top, a
# 1.1B model reliably drifted into answering the question in English.
PANDAS_USER_TEMPLATE = """Columns in `df`:
{schema}

Question: {question}"""

PANDAS_FINAL_INSTRUCTION = "\n\nReply with only a python code block that assigns to `result`."

RETRY_NOTE = """

That code failed:
```python
{code}
```
Error: {error}
Fix it."""

# Distinct from RETRY_NOTE: a reply with no code at all is a different mistake
# from a reply with broken code, and telling the model which one it made is the
# whole point of feeding the failure back.
NO_CODE_NOTE = """

Your previous reply was prose, not code. Prose is never a valid answer here."""

# Truncation guard: a pandas traceback can run to thousands of characters, and
# on a 2k-context model one unbounded error note is enough to push the schema
# out of the window on the retry.
MAX_ERROR_CHARS = 300


def build_pandas_messages(question: str, schema: str, failed_attempts: Optional[List[dict]] = None) -> list:
    """Build the chat-messages list for one pandas code-generation attempt.

    `failed_attempts` is the list of {"code", "error"} dicts from prior tries
    in this same retry loop (most recent last). Feeding the failure back into
    the prompt is what lets the agent correct itself within one question's
    retry budget, rather than repeating the same broken code.
    """
    body = PANDAS_USER_TEMPLATE.format(schema=schema, question=question)
    for attempt in failed_attempts or []:
        code = (attempt.get("code") or "").strip()
        if code:
            error = (attempt.get("error") or "").strip()
            if len(error) > MAX_ERROR_CHARS:
                error = error[:MAX_ERROR_CHARS] + " [...]"
            body += RETRY_NOTE.format(code=code, error=error)
        else:
            body += NO_CODE_NOTE
    body += PANDAS_FINAL_INSTRUCTION

    return [
        {"role": "system", "content": PANDAS_SYSTEM_PROMPT},
        {"role": "user", "content": body},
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
