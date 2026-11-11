"""Local llama.cpp GGUF wrapper.

Three model-specific hazards are handled here, all of which degrade the
answer silently rather than raising:

1. **The chat template.** It was hardcoded to "zephyr", so every model got
   Zephyr's control tokens whatever its own template said. Wrong tokens leak
   into the reply and the model stops treating the system turn as
   instructions. It now comes from config, and `None` -- the right setting
   for Gemma, Phi and Qwen -- lets llama.cpp use the template inside the GGUF.

2. **No system role.** Gemma's template has no system turn at all. A system
   message handed to it is dropped or rejected depending on the template,
   which would silently discard the personalization block built in
   rag/prompts.py. When the active template has no system role, the system
   content is folded into the first user turn instead.

3. **Context beyond training.** `n_ctx` does not extend a model; running past
   the positions it was trained on degenerates the output instead of raising.
   The trained length is read from the GGUF and clamped to.

Whatever it resolves, it prints -- none of the above is visible otherwise.
"""
import sys
from typing import Any, Dict, List, Optional

from core.text import strip_reasoning
from llama_cpp import Llama

# Registered chat formats whose template has no system role. Anything here
# gets its system message folded into the first user turn.
SYSTEMLESS_FORMATS = {"gemma", "gemma2"}

def _trained_ctx(model) -> Optional[int]:
    """The context length the model was trained at, or None if unknowable."""
    try:
        value = int(model._model.n_ctx_train())
        if value > 0:
            return value
    except Exception:
        pass
    for key, value in (getattr(model, "metadata", None) or {}).items():
        if key.endswith(".context_length"):
            try:
                parsed = int(value)
            except (TypeError, ValueError):
                continue
            if parsed > 0:
                return parsed
    return None


def _supports_system(model, chat_format: Optional[str]) -> bool:
    """Whether the active chat template has a system role.

    With an explicit `chat_format` the answer is the format's own; otherwise
    the GGUF's Jinja template is inspected, and a template that never
    mentions "system" cannot be carrying one.
    """
    if chat_format:
        return chat_format.lower() not in SYSTEMLESS_FORMATS
    template = (getattr(model, "metadata", None) or {}).get("tokenizer.chat_template") or ""
    return "system" in template.lower() if template else True


def fold_system_into_user(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Move system content into the first user turn, for templates without one.

    The system message carries the persona and the user's dietary group; on a
    template with no system role it would otherwise be dropped on the floor.
    """
    system = "\n\n".join(m["content"] for m in messages if m.get("role") == "system" and m.get("content"))
    rest = [m for m in messages if m.get("role") != "system"]
    if not system:
        return rest or list(messages)
    for i, message in enumerate(rest):
        if message.get("role") == "user":
            merged = dict(message)
            merged["content"] = f"{system}\n\n{message.get('content', '')}"
            return rest[:i] + [merged] + rest[i + 1:]
    return [{"role": "user", "content": system}] + rest


class LocalLLM:
    """Thin wrapper around a local llama.cpp GGUF model for chat-style generation."""

    def __init__(
        self,
        repo_id: str = "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
        filename: str = "*Q4_K_M.gguf",
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,
        chat_format: Optional[str] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.1,
        top_p: float = 0.9,
        verbose: bool = False,
    ):
        print(f"Loading {repo_id} ({filename})...")
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.last_prompt_tokens = 0

        # Passing chat_format=None is NOT the same as omitting it: None would
        # override whatever template llama.cpp found inside the GGUF.
        extra: Dict[str, Any] = {}
        if chat_format:
            extra["chat_format"] = chat_format

        self.model = self._load(repo_id, filename, n_ctx, n_gpu_layers, verbose, extra)

        trained = _trained_ctx(self.model)
        if trained and n_ctx > trained:
            print(f"  !! n_ctx={n_ctx} exceeds this model's trained context of {trained}; "
                  f"reloading clamped to {trained}. Running past it degrades output silently.")
            self.model = self._load(repo_id, filename, trained, n_gpu_layers, verbose, extra)
            n_ctx = trained

        self.n_ctx = n_ctx
        self.chat_format = getattr(self.model, "chat_format", None) or chat_format
        self.supports_system = _supports_system(self.model, chat_format)
        print(f"  n_ctx={self.n_ctx} (trained: {trained or 'unknown'}), "
              f"chat_format={self.chat_format!r}, system role={'yes' if self.supports_system else 'FOLDED into the user turn'}")

    @staticmethod
    def _load(repo_id, filename, n_ctx, n_gpu_layers, verbose, extra):
        return Llama.from_pretrained(repo_id=repo_id, filename=filename, n_ctx=n_ctx,
                                     n_gpu_layers=n_gpu_layers, verbose=verbose, **extra)

    def token_count(self, text: str) -> int:
        if not text:
            return 0
        return len(self.model.tokenize(text.encode("utf-8"), add_bos=False, special=False))

    def prompt_tokens(self, messages: List[Dict[str, str]]) -> int:
        return sum(self.token_count(m.get("content") or "") for m in messages) + 8 * len(messages)

    def generate(self, messages, max_new_tokens: Optional[int] = None) -> str:
        """Generate a reply for a chat-messages list: [{"role", "content"}, ...].

        `messages` is the single, consistent prompt shape used everywhere in
        this app -- see rag.prompts.build_messages and agents.prompts.
        """
        if not self.supports_system:
            messages = fold_system_into_user(messages)

        budget = max_new_tokens or self.max_new_tokens
        self.last_prompt_tokens = self.prompt_tokens(messages)
        if self.last_prompt_tokens + budget > self.n_ctx:
            # llama.cpp truncates rather than raising, and the damage only
            # shows up later as a nonsense answer.
            print(f"  !! prompt {self.last_prompt_tokens} tok + reply {budget} tok > n_ctx "
                  f"{self.n_ctx}. Output past this point is unreliable.", file=sys.stderr)

        result = self.model.create_chat_completion(
            messages=messages,
            max_tokens=budget,
            temperature=self.temperature,
            top_p=self.top_p,
        )
        return strip_reasoning(result["choices"][0]["message"]["content"])
