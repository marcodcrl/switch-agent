import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


class LocalLLM:
    """Thin wrapper around a local HuggingFace causal LM for chat-style generation."""

    def __init__(self, model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0", device="cpu"):
        self.device = torch.device(device)

        print(f"Loading {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
        )
        self.model.to(self.device)
        self.model.eval()

        # Ensure a pad token exists (critical for LLaMA-style models)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def generate(self, messages, max_new_tokens=150):
        """Generate a reply for a chat-messages list: [{"role", "content"}, ...].

        `messages` is the single, consistent prompt shape used everywhere in
        this app — see rag.prompts.build_messages.
        """
        inputs = self.tokenizer(
            self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            ),
            return_tensors="pt",
        )
        inputs.to(self.device)

        outputs = self.model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.1,
            top_p=0.9,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        response = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        return response.strip()
