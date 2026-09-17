from llama_cpp import Llama


class LocalLLM:
    """Thin wrapper around a local llama.cpp GGUF model for chat-style generation."""

    def __init__(
        self,
        repo_id="TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
        filename="*Q4_K_M.gguf",
        n_ctx=4096,
        n_gpu_layers=-1,
    ):
        print(f"Loading {repo_id} ({filename})...")
        self.model = Llama.from_pretrained(
            repo_id=repo_id,
            filename=filename,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
            chat_format="zephyr",
        )

    def generate(self, messages, max_new_tokens=150):
        """Generate a reply for a chat-messages list: [{"role", "content"}, ...].

        `messages` is the single, consistent prompt shape used everywhere in
        this app — see rag.prompts.build_messages. llama.cpp applies the
        GGUF's own chat template internally, so no tokenizer/template
        handling is needed here.
        """
        result = self.model.create_chat_completion(
            messages=messages,
            max_tokens=max_new_tokens,
            temperature=0.1,
            top_p=0.9,
        )
        return result["choices"][0]["message"]["content"].strip()
