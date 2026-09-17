"""Local llama.cpp GGUF wrapper.

Two model-specific hazards are handled here, both learned on
TinyLlama-1.1B-Chat:

1. `n_ctx` does not extend a model. Asking llama.cpp for more context than
   the model was trained on runs attention over positions it never saw, and
   small models answer with degenerate token soup rather than failing
   loudly. The trained context is read back from the GGUF and clamped to.

2. The chat template is inferred from GGUF metadata, and that inference is
   not always right. TinyLlama-1.1B-Chat uses the Zephyr format; when the
   metadata is missing, llama-cpp-python falls back to llama-2 and feeds the
   model control tokens it does not recognise. `chat_format` overrides it.

Both failures are silent by default, so the constructor prints what it
actually resolved and `generate()` warns when a prompt cannot fit.
"""
import sys
from typing import Any, Dict, List, Optional

from llama_cpp import Llama


def _trained_ctx(model) -> Optional[int]:
    """The context length the model was trained at, or None if unknowable.

    Tries the direct llama.cpp accessor first, then the GGUF metadata, whose
    key is architecture-prefixed (`llama.context_length`, `gemma.context_length`,
    ...) -- hence the suffix match rather than a fixed key.
    """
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


class LocalLLM:
    """Thin wrapper around a local llama.cpp GGUF model for chat-style generation."""

    def __init__(
        self,
        repo_id: str = "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
        filename: str = "*Q4_K_M.gguf",
        n_ctx: int = 2048,
        n_gpu_layers: int = -1,
        chat_format: Optional[str] = None,
        max_new_tokens: int = 300,
        temperature: float = 0.0,
        top_p: float = 0.9,
        verbose: bool = False,
    ):
        print(f"Loading {repo_id} ({filename})...")
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.last_prompt_tokens = 0
        self.last_overflow = False

        # Passing chat_format=None is NOT the same as omitting it: None would
        # override whatever template llama.cpp detected in the GGUF, so the
        # key is only added when a real override was asked for.
        extra: Dict[str, Any] = {}
        if chat_format:
            extra["chat_format"] = chat_format

        self.model = self._load(repo_id, filename, n_ctx, n_gpu_layers, verbose, extra)

        trained = _trained_ctx(self.model)
        if trained and n_ctx > trained:
            print(
                f"  !! n_ctx={n_ctx} exceeds this model's trained context of "
                f"{trained}. Reloading clamped to {trained} -- running past the "
                f"trained window degrades output silently, it does not raise."
            )
            self.model = self._load(repo_id, filename, trained, n_gpu_layers, verbose, extra)
            n_ctx = trained

        self.n_ctx = n_ctx
        self.trained_ctx = trained
        self.model_id = f"{repo_id}/{filename}"
        print(
            f"  n_ctx={self.n_ctx} (trained: {trained if trained else 'unknown'}), "
            f"chat_format={getattr(self.model, 'chat_format', None)!r}, "
            f"n_gpu_layers={n_gpu_layers}"
        )

    @staticmethod
    def _load(repo_id, filename, n_ctx, n_gpu_layers, verbose, extra):
        return Llama.from_pretrained(
            repo_id=repo_id,
            filename=filename,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=verbose,
            **extra,
        )

    def token_count(self, text: str) -> int:
        """Token length of `text` under this model's own tokenizer."""
        if not text:
            return 0
        return len(self.model.tokenize(text.encode("utf-8"), add_bos=False, special=False))

    def prompt_tokens(self, messages: List[Dict[str, str]]) -> int:
        """Approximate prompt length, including chat-template scaffolding.

        The scaffolding allowance is a per-message constant rather than an
        exact render: templates differ per model and the point here is a
        budget check, not an exact count.
        """
        total = sum(self.token_count(m.get("content") or "") for m in messages)
        return total + 8 * len(messages)

    def fits(self, messages: List[Dict[str, str]], max_new_tokens: Optional[int] = None) -> bool:
        budget = max_new_tokens or self.max_new_tokens
        return self.prompt_tokens(messages) + budget <= self.n_ctx

    def generate(self, messages, max_new_tokens: Optional[int] = None) -> str:
        """Generate a reply for a chat-messages list: [{"role", "content"}, ...].

        `messages` is the single, consistent prompt shape used everywhere in
        this app -- see rag.prompts.build_messages and agents.prompts. llama.cpp
        applies the chat template internally.
        """
        budget = max_new_tokens or self.max_new_tokens
        self.last_prompt_tokens = self.prompt_tokens(messages)
        self.last_overflow = self.last_prompt_tokens + budget > self.n_ctx
        if self.last_overflow:
            # llama.cpp does not raise on overflow; it truncates or wraps, and
            # the damage only shows up as a nonsense answer much later. One
            # line at the moment it happens saves an evening of bisecting an
            # eval report.
            print(
                f"  !! prompt {self.last_prompt_tokens} tok + reply {budget} tok "
                f"> n_ctx {self.n_ctx}. Output past this point is unreliable.",
                file=sys.stderr,
            )
        result = self.model.create_chat_completion(
            messages=messages,
            max_tokens=budget,
            temperature=self.temperature,
            top_p=self.top_p,
        )
        return result["choices"][0]["message"]["content"].strip()
