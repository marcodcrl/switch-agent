# llm_loader.py
# import torch
# from transformers import AutoTokenizer, AutoModelForCausalLM

# class LocalLLM:
#     def __init__(self, model_name, device="cpu"):
#         self.device = torch.device(device)

#         print(f"Caricamento {model_name}...")
#         self.tokenizer = AutoTokenizer.from_pretrained(
#             model_name,
#             trust_remote_code=True
#         )

#         self.model = AutoModelForCausalLM.from_pretrained(
#             model_name,
#             torch_dtype=torch.float32 if device == "cpu" else torch.float16,
#             trust_remote_code=True,
#             low_cpu_mem_usage=True
#         )

#         self.model.to(self.device)
#         self.model.eval()

#     def generate(
#         self,
#         prompt: str,
#         max_new_tokens: int = 150,
#         temperature: float = 0.7,
#         top_p: float = 0.9
#     ):
#         messages = [{"role": "user", "content": prompt}]

#         inputs = self.tokenizer.apply_chat_template(
#             messages,
#             return_tensors="pt",
#             add_generation_prompt=True
#         ).to(self.device)

#         outputs = self.model.generate(
#             inputs,
#             max_new_tokens=max_new_tokens,
#             do_sample=True,
#             temperature=temperature,
#             top_p=top_p,
#             pad_token_id=self.tokenizer.eos_token_id
#         )

#         response = self.tokenizer.decode(
#             outputs[0][inputs.shape[1]:],
#             skip_special_tokens=True
#         )

#         return response.strip()

#         # return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
    
#     def chat(self, user_message, max_new_tokens=200):
#         messages = [
#             {
                
#                 "role": "system",
#                 "content": "You are a helpful, knowledgeable scientific assistant. The following is a conversation between a knowledgeable AI assistant and a user. The assistant gives clear and helpful answers."
#             },
#             {
#                 "role": "user",
#                 "content": user_message
#             }
#         ]

#         inputs = self.tokenizer.apply_chat_template(
#             messages,
#             return_tensors="pt",
#             add_generation_prompt=True
#         ).to(self.device)

#         outputs = self.model.generate(
#             inputs,
#             max_new_tokens=max_new_tokens,
#             temperature=0.8,
#             do_sample=True,
#             top_p=0.95,
#             pad_token_id=self.tokenizer.eos_token_id
#         )

#         return self.tokenizer.decode(
#             outputs[0][inputs.shape[1]:],
#             skip_special_tokens=True
#         ).strip()
    


import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

class LocalLLM:
    def __init__(self, model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0", device="cpu"):
        self.device = torch.device(device)
        
        print(f"Caricamento {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True
        )
        self.model.to(self.device)
        self.model.eval()

    def generate(self, prompt=None, messages=None, max_new_tokens=150):
        # Formato chat
        if messages is None and prompt is not None:
            messages = [
                {"role": "system", "content": "You are a helpful, knowledgeable scientific assistant. The following is a conversation between a knowledgeable AI assistant and a user. The assistant gives clear and helpful answers."},
                {"role": "user", "content": prompt}
            ]
        elif messages is None and prompt is None:
            raise ValueError("messages and prompt cannot be both None")
        
            # Ensure pad token exists (critical for LLaMA-style models)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Apply chat template → returns tokenized tensors
        inputs = inputs = self.tokenizer(
            self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            ),
            return_tensors="pt"
        )

        # Generate with explicit attention mask (IMPORTANT)
        outputs = self.model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.1,
            top_p=0.9,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id
        )

        # Decode only newly generated tokens
        response = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True)

        return response.strip()