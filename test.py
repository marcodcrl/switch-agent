import time
import torch
from transformers import pipeline

model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
model_id = "Qwen/Qwen1.5-0.5B-Chat"
model_id = "meta-llama/Llama-2-7b-chat-hf"

# ----------------------------
# 1. Create pipeline
# ----------------------------
pipe = pipeline(
    "text-generation",
    model=model_id,
    device=0 if torch.cuda.is_available() else -1
)

# ----------------------------
# 2. Check GPU status
# ----------------------------
print("\n=== GPU CHECK ===")
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("Memory allocated:", torch.cuda.memory_allocated() / 1024**3, "GB")

# ----------------------------
# 3. Proper TinyLlama prompt format
# ----------------------------
prompt = "### User:\nWho are you?\n\n### Assistant:\n"

# ----------------------------
# 4. Run inference with timing
# ----------------------------
if torch.cuda.is_available():
    torch.cuda.synchronize()

start = time.time()

out = pipe(
    prompt,
    max_new_tokens=100,
    do_sample=True,
    temperature=0.7,
    return_full_text=False
)

if torch.cuda.is_available():
    torch.cuda.synchronize()

end = time.time()

# ----------------------------
# 5. Print output
# ----------------------------
print("\n=== OUTPUT ===")
print(out[0]["generated_text"])

# ----------------------------
# 6. Performance metrics
# ----------------------------
elapsed = end - start

print("\n=== PERF ===")
print("Time (s):", elapsed)

# rough token estimate
text = out[0]["generated_text"]
approx_tokens = len(text.split())

print("Approx tokens:", approx_tokens)
print("Tokens/sec:", approx_tokens / elapsed)