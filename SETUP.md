# Switch Agent — Setup & Run Guide (`llamacpp` branch)

Step-by-step instructions to get the Switch Agent (RAG + pandas agent on a local llama.cpp model) running from scratch.

> ✅ **Tested on the Cassandra HPC cluster** (GPU node, `cuda-toolkit/12.9` module).
> Other Linux + NVIDIA GPU machines should work, but the commands below follow the Cassandra setup.

**Prerequisites:** `git`, conda (Miniconda / Miniforge / Anaconda), and an NVIDIA GPU node.

---

## 0. Load CUDA — every time ⚠️

On Cassandra, run this **in every new shell or job** before installing *or* running anything:

```bash
module load cuda-toolkit/12.9
```

It is needed in two places:
- **at install time**: `llama-cpp-python` is compiled from source against CUDA (`nvcc`);
- **at run time**: the compiled library links against the CUDA libraries from this module. Without it, the model fails to load or silently falls back to CPU.

Quick check:

```bash
nvcc --version     # should report release 12.9
nvidia-smi         # should list a GPU (only on a GPU node)
```

> **Tip:** if `conda` is not found on Cassandra, load it from the module system first (run `module avail` to find the conda/anaconda module).

---

## 1. Clone the repository

```bash
# SSH (requires an SSH key added to your GitHub account)
git clone git@github.com:marcodcrl/switch-agent.git

# or HTTPS
# git clone https://github.com/marcodcrl/switch-agent.git

cd switch-agent
```

---

## 2. Check out the `llamacpp` branch

```bash
git fetch origin
git checkout llamacpp
git branch        # the active branch is marked with *
```

> This repo has **no submodules**. The knowledge-base PDFs (`data/knowledge_base/`), the survey dataset (`data/datasets/unified_surveys.csv`), and the personalization model (`mlruns/`) are all included in the clone.

---

## 3. Create the conda environment

```bash
conda create -n switch-agent python=3.11 -y
conda activate switch-agent
```

---

## 4. Install the requirements

Follow this order, with `cuda-toolkit/12.9` loaded (step 0) and the env active.

### 4a. PyTorch (used by the embedding model and the reranker)

```bash
pip install torch==2.3.1+cu118 torchvision==0.18.1+cu118 --index-url https://download.pytorch.org/whl/cu118
```

### 4b. llama-cpp-python **with CUDA** (the tricky part)

A plain `pip install llama-cpp-python` builds a **CPU-only** version, so the model runs extremely slowly. Build it with CUDA instead:

```bash
module load cuda-toolkit/12.9
CMAKE_ARGS="-DGGML_CUDA=on" FORCE_CMAKE=1 pip install llama-cpp-python --no-cache-dir --force-reinstall
```

- The build compiles llama.cpp and takes **several minutes**. This is normal.
- Run it on a **GPU node**, so the build detects the right GPU architecture.
- `--no-cache-dir --force-reinstall` make sure pip doesn't reuse an older CPU-only wheel from its cache.

Verify that GPU offload is available:

```bash
python -c "import llama_cpp; print('GPU offload:', llama_cpp.llama_supports_gpu_offload())"
# expected: GPU offload: True
```

### 4c. Everything else

```bash
pip install -r requirements.txt
pip install scikit-learn
```

> `scikit-learn` is not in `requirements.txt`, but the personalization model (`mlruns/.../rf_model.pkl`, `imputer.pkl`, …) needs it to load.
> Without it, the app still starts but prints `⚠️ ML enricher not available` and runs without personalization.

⚠️ **Don't let pip replace llama-cpp-python.** If `pip install -r requirements.txt` re-installs `llama-cpp-python`, the CUDA build is lost. Re-run the check from 4b; if it prints `False`, repeat step 4b.

---

## 5. (Recommended) Set the Hugging Face cache location

The first run downloads models from Hugging Face. The default LLM in `core/config.py` (`unsloth/gemma-4-31B-it-GGUF`, file `gemma-4-31B-it-Q8_0.gguf`) is **~30+ GB**, which can exceed your home-directory quota.
Point the cache at a large filesystem (work/scratch area):

```bash
export HF_HOME=/path/to/your/work/area/hf_cache
```

Add this line to your `~/.bashrc` to make it permanent.

> **Smaller model for quick tests:** in `core/config.py`, switch to the commented alternative:
> ```python
> LLM_REPO_ID = "bartowski/microsoft_Phi-4-mini-instruct-GGUF"
> LLM_GGUF_FILENAME = "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf"
> ```
> The 31B Q8_0 model needs a GPU with enough memory (~35+ GB VRAM) to offload all layers (`LLM_GPU_LAYERS = -1`).

---

## 6. Build the knowledge base (first time only)

This chunks the files in `data/knowledge_base/`, embeds them, and creates the on-disk Qdrant store (`qdrant_db/`) and the BM25 corpus (`data/docstore.jsonl`):

```bash
python -m ingestion.ingest --recreate --dry-run                # optional: preview, writes nothing
python -m ingestion.ingest --recreate --exclude 'README.md'    # build it
```

Re-run with `--recreate` whenever you add or change files in `data/knowledge_base/`.

---

## 7. Run it

Every time, in a fresh shell on a GPU node:

```bash
module load cuda-toolkit/12.9
conda activate switch-agent
cd switch-agent
```

Then pick **one** of the following.

### Option A — Interactive CLI (simplest)

```bash
python -m app.cli
```

### Option B — API server (FastAPI)

```bash
uvicorn app.api:app --host 127.0.0.1 --port 8001
```

Test it from another shell on the same node:

```bash
curl -X POST localhost:8001/agents/pandas/solve \
  -H 'Content-Type: application/json' \
  -d '{"question": "How many rows does the dataset contain?"}'
```

### Option C — Streamlit UI

```bash
streamlit run app/streamlit_app.py
```

The first launch downloads the LLM, the embedding model, and the reranker, so it takes a while. Later launches use the cache.

### Opening the API / UI from your laptop

The server runs on the cluster, so forward the port over SSH from your laptop (replace the placeholders):

```bash
# API (port 8001); for Streamlit use 8501
ssh -L 8001:localhost:8001 <user>@<cassandra-login-host>
```

If the app runs on a **compute node** rather than the login node, forward through the login node to it:

```bash
ssh -L 8001:<compute-node-name>:8001 <user>@<cassandra-login-host>
# and start uvicorn with --host 0.0.0.0 so it accepts connections from the login node
```

Then open <http://localhost:8001/docs> (API) or <http://localhost:8501> (Streamlit) in your browser.

---

## 8. Run the tests (optional)

The model is stubbed out, so no GPU is needed:

```bash
python -m unittest discover tests
```

---

## Quick reference

```bash
# --- one-time setup ---
module load cuda-toolkit/12.9
git clone git@github.com:marcodcrl/switch-agent.git && cd switch-agent
git checkout llamacpp
conda create -n switch-agent python=3.11 -y
conda activate switch-agent
pip install torch==2.3.1+cu118 torchvision==0.18.1+cu118 --index-url https://download.pytorch.org/whl/cu118
CMAKE_ARGS="-DGGML_CUDA=on" FORCE_CMAKE=1 pip install llama-cpp-python --no-cache-dir --force-reinstall
pip install -r requirements.txt
pip install scikit-learn
python -c "import llama_cpp; print(llama_cpp.llama_supports_gpu_offload())"   # must print True
export HF_HOME=/path/to/your/work/area/hf_cache
python -m ingestion.ingest --recreate --exclude 'README.md'

# --- every run ---
module load cuda-toolkit/12.9
conda activate switch-agent
python -m app.cli          # or: uvicorn app.api:app --host 127.0.0.1 --port 8001
```

---

## Personalization model

By default the agent loads the personalization model from the bundled `mlruns/` folder (run id `98c02673ce8c44a3b68ec64732a164cb`).
To use a different run, edit `MLRUNS_DIR` / `DEFAULT_MLFLOW_RUN_ID` in `core/config.py`.
To train new models, use the [switchquest-xai](https://github.com/marcodcrl/switchquest-xai) repo (branch `en_version`).

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Model is extremely slow; `nvidia-smi` shows no GPU usage | `llama-cpp-python` is a CPU build. Load `cuda-toolkit/12.9` and redo step 4b, then check that `llama_supports_gpu_offload()` prints `True` |
| `nvcc: command not found` / CUDA not found during the build | `module load cuda-toolkit/12.9` was not run in this shell |
| `libcudart.so.12` / `libcublas` not found at run time | Same: load the CUDA module before running |
| `CUDA error: out of memory` when loading the LLM | The model is too big for the GPU. Use a smaller GGUF (step 5) or lower `LLM_GPU_LAYERS` in `core/config.py` |
| `unknown model architecture` when loading the GGUF | The installed `llama-cpp-python` is older than the model. Reinstall the latest version (step 4b) or switch to an older model |
| `Disk quota exceeded` during the model download | Set `HF_HOME` to a large filesystem (step 5) |
| `ModuleNotFoundError: No module named 'langchain_core'` (or `langchain.retrievers`) | `pip install -r requirements.txt` did not finish, or installed langchain 1.x. Re-run `pip install -r requirements.txt` (it pins langchain to 0.3.x) and read the end of its output for errors |
| `⚠️ ML enricher not available` | `pip install scikit-learn` |
| Retrieval returns nothing / Qdrant collection missing | Run the ingestion (step 6) |
| `Permission denied (publickey)` when cloning | Use the HTTPS URL, or add your SSH key to GitHub |
