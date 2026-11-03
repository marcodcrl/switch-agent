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
git clone --recurse-submodules git@github.com:marcodcrl/switch-agent.git

# or HTTPS
# git clone --recurse-submodules https://github.com/marcodcrl/switch-agent.git

cd switch-agent

# already cloned without --recurse-submodules?
git submodule update --init
```

---

## 2. Check out the `llamacpp` branch

```bash
git fetch origin
git checkout llamacpp
git branch        # the active branch is marked with *
```

> The knowledge-base PDFs (`data/knowledge_base/`) and the survey dataset (`data/datasets/unified_surveys.csv`) are included in the clone.
>
> **One submodule:** `switchquest-xai/` holds the dietary clustering that personalizes answers, pinned to the revision this app was built against — hence `--recurse-submodules`. It is optional: without it the agent answers, just without a user's dietary group. One file it needs is not in the repository (`rf_model.pkl`, excluded there by `*.pkl`); the API prints what to do on startup. See [docs/personalization.md](docs/personalization.md).

---

## 3. Create the conda environment

```bash
conda create -n switch-agent python=3.11 -y
conda activate switch-agent
```

---

## 4. Install the requirements

Follow this order, with `cuda-toolkit/12.9` loaded (step 0) and the env active.
**The order matters:** `pip install -r requirements.txt` can replace both `llama-cpp-python` and `torch` with builds that don't match Cassandra's GPUs, so those two are fixed up last.

### 4a. Everything else

```bash
pip install -r requirements.txt
```

> `requirements.txt` pins LangChain to the 0.3 line (`rag/retriever.py` needs `langchain.retrievers`, which LangChain 1.x removed) and includes `scikit-learn`, which the personalization model (`mlruns/.../rf_model.pkl`, `imputer.pkl`, …) needs to load.

### 4b. llama-cpp-python **with CUDA** (the tricky part)

The `llama-cpp-python` that `requirements.txt` installs is **CPU-only**, so the model runs extremely slowly. Rebuild it with CUDA:

```bash
module load cuda-toolkit/12.9
CMAKE_ARGS="-DGGML_CUDA=on" FORCE_CMAKE=1 pip install llama-cpp-python --no-cache-dir --force-reinstall --no-deps
```

- The build compiles llama.cpp and takes **several minutes**. This is normal.
- Run it on a **GPU node**, so the build detects the right GPU architecture.
- `--no-cache-dir --force-reinstall` make sure pip doesn't reuse a CPU-only wheel from its cache.

### 4c. PyTorch matching the GPU driver (used by the embedding model and the reranker)

The NVIDIA driver on the Cassandra GPU nodes supports up to **CUDA 12.6** (`nvidia-smi` shows `CUDA Version: 12.6`).
The `torch` that pip pulls in by default is built for a newer CUDA, so it silently runs on CPU. Install the CUDA 12.6 build instead:

```bash
pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu126
pip uninstall -y torchvision     # not used by the project; see the note below
```

> **Don't keep `torchvision`.** The project doesn't use it, but `transformers` imports it whenever it's installed. If its version doesn't match `torch`, every import fails with `operator torchvision::nms does not exist`.

> On another machine, pick the PyTorch build that matches **its** driver: check `CUDA Version` in `nvidia-smi` and use the matching index (`cu118`, `cu121`, `cu124`, `cu126`, …) from [pytorch.org](https://pytorch.org/get-started/locally/).

### 4d. Verify the GPU setup

```bash
python -c "import llama_cpp; print('llama.cpp GPU offload:', llama_cpp.llama_supports_gpu_offload())"
python -c "import torch; print('torch', torch.__version__, '| CUDA', torch.version.cuda, '| GPU available:', torch.cuda.is_available())"
```

Both must print `True`. If not, see Troubleshooting. Re-run these two checks after **any** later `pip install`.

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
export OMP_NUM_THREADS=8   # optional, see Troubleshooting
```

> Make sure the prompt shows **`(switch-agent)`**. If another env is active (e.g. one from a different project), you get `ModuleNotFoundError` for packages that are actually installed.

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
# --- one-time setup (on a GPU node) ---
module load cuda-toolkit/12.9
git clone --recurse-submodules git@github.com:marcodcrl/switch-agent.git && cd switch-agent
git checkout llamacpp
conda create -n switch-agent python=3.11 -y
conda activate switch-agent
pip install -r requirements.txt
CMAKE_ARGS="-DGGML_CUDA=on" FORCE_CMAKE=1 pip install llama-cpp-python --no-cache-dir --force-reinstall --no-deps
pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu126
pip uninstall -y torchvision
python -c "import llama_cpp; print(llama_cpp.llama_supports_gpu_offload())"   # must print True
python -c "import torch; print(torch.cuda.is_available())"                    # must print True
export HF_HOME=/path/to/your/work/area/hf_cache
python -m ingestion.ingest --recreate --exclude 'README.md'

# --- every run ---
module load cuda-toolkit/12.9
conda activate switch-agent
export OMP_NUM_THREADS=8   # optional: silences onnxruntime thread-affinity errors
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
| `RuntimeError: operator torchvision::nms does not exist` → `Could not import module 'PreTrainedModel'` / `'CodeCarbonCallback'` | `torch` and `torchvision` versions don't match. Remove it: `pip uninstall -y torchvision` |
| `FutureWarning: Using TRANSFORMERS_CACHE is deprecated` | Harmless. `unset TRANSFORMERS_CACHE` and use `HF_HOME` (step 5) instead |
| `UserWarning: CUDA initialization: The NVIDIA driver on your system is too old (found version 12060)` | `torch` was built for a newer CUDA than the node's driver (12.6), so it runs on CPU. Redo step 4c |
| Hundreds of `[E:onnxruntime ...] pthread_setaffinity_np failed ... error code: 22` lines | Harmless: the job can only use some of the node's cores. Silence them with `export OMP_NUM_THREADS=<number of cores in your job>` |
| `ModuleNotFoundError` for a package you already installed | The wrong conda env is active. Check the prompt / `which python`, then `conda activate switch-agent` |
| `⚠️ ML enricher not available` | `pip install scikit-learn` |
| Retrieval returns nothing / Qdrant collection missing | Run the ingestion (step 6) |
| `Permission denied (publickey)` when cloning | Use the HTTPS URL, or add your SSH key to GitHub |


module load cuda-toolkit/12.9
export CUDACXX=$(which nvcc)
pip uninstall -y llama-cpp-python
CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=90" FORCE_CMAKE=1 \
  pip install llama-cpp-python --no-cache-dir --force-reinstall --no-deps -v 2>&1 | tee llama_build.log


python -c "import llama_cpp; print(llama_cpp.llama_supports_gpu_offload())"   # must be True