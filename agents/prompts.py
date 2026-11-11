"""Prompt templates for the pandas code agent and the planner's routing /
stop-condition decisions -- the same "one place builds this prompt"
principle as rag/prompts.py, so wording stays consistent across retries and
between the CLI / API / Streamlit call sites.
"""
import json
import re
from typing import List, Optional

from core.text import strip_reasoning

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


ROUTER_PROMPT = """You are a router. Choose the one tool that should answer the question. Reply with exactly one word and nothing else.

- rag: anything answered from documents -- concepts, explanations, definitions, mechanisms, research findings, policy, recommendations, advice. This is the usual answer.
- pandas: ONLY when the question asks for a number computed over the survey respondents below -- a count, an average, a percentage, a distribution. If no number has to be calculated, it is not pandas.
- none: greetings and small talk.

The survey holds individual people's answers: {dataset_summary}

Question: How many respondents eat red meat almost every day?
Answer: pandas
Question: Why is red meat associated with higher greenhouse gas emissions?
Answer: rag
Question: What percentage of people said they would change their diet?
Answer: pandas
Question: What role does consumer trust play in building local food networks?
Answer: rag
Question: Good morning
Answer: none

Question: {question}
Answer:"""


def build_router_messages(question: str, dataset_summary: str) -> list:
    return [{"role": "user", "content": ROUTER_PROMPT.format(question=question, dataset_summary=dataset_summary)}]


ROUTES = ("pandas", "rag", "none")


def parse_route(raw: str) -> str:
    """Pull a valid route label out of the model's reply.

    Read line by line from the end, because the decision is the last thing a
    model says. A line that is exactly a label is taken as the answer; a line
    naming exactly one label is taken as the answer; a line naming several --
    the prompt echoed back, or reasoning weighing them up -- decides nothing
    and the search continues.

    The first version scanned the labels in a fixed order and returned the
    first one found anywhere, so any reply mentioning "pandas" went to
    pandas, including one ruling it out. Falling back to "rag" is deliberate:
    it is the tool that can answer any question, and a wrong pandas route
    costs the answer its retrieval and its personalization.
    """
    cleaned = strip_reasoning(raw or "").lower()
    lines = [ln for ln in (re.sub(r"[^a-z]+", " ", ln).strip() for ln in cleaned.splitlines()) if ln]

    for line in reversed(lines):
        if line in ROUTES:
            return line
    for line in reversed(lines):
        named = {route for route in ROUTES if re.search(rf"\b{route}\b", line)}
        if len(named) == 1:
            return named.pop()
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
