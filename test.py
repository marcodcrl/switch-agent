import time

from llama_cpp import Llama

repo_id, filename = "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF", "*Q4_K_M.gguf"
repo_id, filename = "Qwen/Qwen1.5-0.5B-Chat-GGUF", "*q4_k_m.gguf"
repo_id, filename = "TheBloke/Llama-2-7B-Chat-GGUF", "*Q4_K_M.gguf"

n_gpu_layers = -1  # -1 offloads all layers to GPU (requires a CUDA build of llama-cpp-python)

# ----------------------------
# 1. Load model
# ----------------------------
llm = Llama.from_pretrained(
    repo_id=repo_id,
    filename=filename,
    n_ctx=4096,
    n_gpu_layers=n_gpu_layers,
    verbose=False,
)

# ----------------------------
# 2. Check GPU offload status
# ----------------------------
print("\n=== GPU CHECK ===")
print("n_gpu_layers requested:", n_gpu_layers, "(all)" if n_gpu_layers == -1 else "")

# ----------------------------
# 3. Proper TinyLlama prompt format
# ----------------------------
prompt = "### User:\nWho are you?\n\n### Assistant:\n"

# ----------------------------
# 4. Run inference with timing
# ----------------------------
start = time.time()

out = llm(
    prompt,
    max_tokens=100,
    temperature=0.7,
)

end = time.time()

# ----------------------------
# 5. Print output
# ----------------------------
print("\n=== OUTPUT ===")
generated_text = out["choices"][0]["text"]
print(generated_text)

# ----------------------------
# 6. Performance metrics
# ----------------------------
elapsed = end - start

print("\n=== PERF ===")
print("Time (s):", elapsed)

approx_tokens = out["usage"]["completion_tokens"]

print("Approx tokens:", approx_tokens)
print("Tokens/sec:", approx_tokens / elapsed)
