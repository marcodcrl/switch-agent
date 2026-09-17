# The `tinyllama` branch

`main` targets Phi-4-mini. This branch targets **TinyLlama-1.1B-Chat** and
changes the things that a 1.1B model with a 2048-token window needs but a
larger model does not. Nothing here is a bug fix for Phi-4; several changes
are trade-offs that only make sense at this size.

## Why the branch exists

Running TinyLlama against `main`'s configuration produced two distinct
failures, in this order.

**1. Token soup.** Every generation came back as sub-word repetition:

```
brbdtdfddudtdtdfdfbbmbrbniftoftfuftdfferferfrbrbrdftftft...
shorts or a short short short to short to shorts...
```

Two causes, both silent:

- `LLM_CTX_SIZE = 4096`, but TinyLlama-1.1B was **trained at 2048**. `n_ctx`
  does not extend a model. Asking llama.cpp for more context than the model
  was trained on runs attention over positions it never saw. It does not
  raise; the output just stops being language.
- The chat template is inferred from GGUF metadata. When that metadata is
  missing, `llama-cpp-python` falls back to the llama-2 format, and
  TinyLlama-1.1B-Chat expects Zephyr (`<|system|>` / `<|user|>` /
  `<|assistant|>`). Wrong control tokens, same symptom.

**2. Prose instead of code.** With the decode fixed, the model answered the
questions in fluent English instead of writing pandas, and invented the
numbers — "the dataset contains 10,000 survey responses" (it has 1,657),
"12 columns" (37). Two tasks simply recited the column list back.

The prompt was 11,308 characters ≈ 2,830 tokens against a real 2,048-token
window, and 8,315 of those characters were `df.head(3).to_string()`. A model
that cannot hold the instruction and the schema at the same time falls back
on continuing the prompt.

## What changed

### `core/config.py`

| Setting | Value | Why |
|---|---|---|
| `LLM_REPO_ID` / `LLM_GGUF_FILENAME` | TinyLlama-1.1B-Chat Q4_K_M | the point of the branch |
| `LLM_CTX_SIZE` | `2048` | the model's real trained context |
| `LLM_CHAT_FORMAT` | `"zephyr"` | overrides unreliable GGUF metadata |
| `LLM_TEMPERATURE` | `0.0` | code has one right answer; sampling noise buys wrong column names |
| `LLM_MAX_NEW_TOKENS` | `256` | prompt + reply must fit in 2048 |
| `SCHEMA_SAMPLE_VALUES` / `SCHEMA_CELL_CHARS` | `2` / `30` | caps schema size |

Set `LLM_CHAT_FORMAT = None` for any model whose GGUF carries a correct
template (Phi-4, Gemma, Qwen) — passing `None` is not the same as passing a
format, and `LocalLLM` omits the argument entirely in that case.

### `llm/loader.py`

- `chat_format` is passed through, and only when it is truthy.
- `n_ctx` is **clamped to the model's trained context**, read from
  `n_ctx_train` with a GGUF-metadata fallback. If the requested value is
  larger the model is reloaded at the trained size and the reason is printed.
- The constructor prints what it actually resolved: `n_ctx`, trained context,
  `chat_format`, `n_gpu_layers`. Both failures above were invisible at
  startup; now neither is.
- `generate()` counts prompt tokens and warns on stderr when
  prompt + reply exceeds `n_ctx`, instead of letting llama.cpp truncate
  silently. `fits()` and `prompt_tokens()` are available to callers.

### `agents/pandas_agent.py`

- `_schema_summary` is one line per column — quoted exact name, dtype, and up
  to two truncated distinct example values — instead of
  `df.head(3).to_string()`, which pads every cell to the widest column.
  **10,535 → 3,894 characters** on `unified_surveys.csv`.
  Column names are quoted because several end in a trailing space, which is
  invisible unquoted and produces a `KeyError` when the model retypes it.
  Row and column counts are deliberately *not* included: "how many rows does
  the dataset have" is a benchmark question, and putting the answer in the
  prompt would let the model hardcode it.
- `_extract_code` returns `""` when the reply contains no runnable python,
  rather than falling back to the raw text. The old fallback handed prose to
  the sandbox, so "the model never wrote code" was reported as a
  `SyntaxError` and read like a code bug — which is how a whole run of prose
  answers came back labelled `error` with no sign that nothing had been
  generated. It also handles a fence left unterminated by the token limit,
  and salvages the leading run of lines that parses when the model appends
  commentary.
- An empty extraction never reaches the sandbox. `exec("")` succeeds and
  leaves `result` undefined, which would otherwise read as a successful run.

### `agents/prompts.py`

- The schema and question moved from the system turn to the **user turn**, and
  the instruction ("reply with only a python code block") is now the last
  thing before generation. Small models weight the end of the prompt far more
  heavily; with the rules only at the top, TinyLlama drifted into prose.
- "You have never seen the data... any number you state without computing it
  is a guess" — aimed squarely at the invented counts.
- Five worked examples, all code-only replies, including one using
  `ast.literal_eval` because nearly every column in this dataset holds a
  stringified list. Examples use invented column names (`City`, `price`), not
  real ones: an example treating `Age` as a plain string would teach the wrong
  pattern for a column that actually holds `"['25-34']"`.
- A prose reply gets a *different* retry note from broken code, so the model
  is told which mistake it made.
- Error text in the retry note is capped at 300 characters. One unbounded
  traceback is enough to push the schema out of a 2k window on retry.

Net effect: **11,308 → ~5,400 characters ≈ 1,350 tokens**, against a budget of
2048 − 256 = 1792.

## Running it

```bash
git checkout tinyllama
uvicorn app.api:app --port 8001
```

Check the startup line before anything else:

```
n_ctx=2048 (trained: 2048), chat_format='zephyr', n_gpu_layers=-1
```

If `chat_format` is not `'zephyr'`, or `n_ctx` does not match the trained
value, stop there — nothing downstream will be meaningful.

Then, from `switch-pandas-benchmark`:

```bash
python evaluate.py --max-attempts 3 ...
```

`MAX_CODE_RETRIES` in this repo is only a **default**. The benchmark client
sends `max_attempts` on every request, and the request wins — so changing the
config here has no effect on a benchmark run. Use the flag.

## What this does not fix

TinyLlama-1.1B-Chat has very little code in its training mix. These changes
remove the config faults and give it the best prompt it can get at this size;
they do not give it the ability to write pandas. If the pass rate is still
poor with a clean startup line, the next move is a model with code in its
training data — `Qwen2.5-Coder-1.5B-Instruct` is the same size class, has a
32k context, and needs only the `LLM_REPO_ID` / `LLM_GGUF_FILENAME` /
`LLM_CHAT_FORMAT = None` / `LLM_CTX_SIZE` lines changed.

A stronger lever for models this small, not implemented here: grammar-constrained
decoding. `llama-cpp-python` accepts a `LlamaGrammar`, which can force the
output to be a fenced python block rather than asking for one politely.
