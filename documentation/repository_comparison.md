# Phase 1: Repository Research, Comparison & Architecture Selection

**Reference Repository Directory:** `E:\jenus training repo\` (shallow clones `--depth 1`, total ~508.4 MB, isolated from `E:\jenus Ai` for easy one-folder deletion).

---

## Inventory Summary (Directly Inspected)

| Repository | Local Path | Disk Size | License | Active Status | Primary Target Hardware |
|---|---|---:|---|---|---|
| **OLMo (`allenai/OLMo`)** | `E:\jenus training repo\OLMo` | 382.41 MB | Apache 2.0 | **Deprecated/Inactive** (`README.md` redirects to `allenai/OLMo-core`) | Multi-GPU clusters (`torchrun --nproc_per_node=8`) |
| **GPT-NeoX (`EleutherAI/gpt-neox`)** | `E:\jenus training repo\gpt-neox` | 8.23 MB | Apache 2.0 | Active (cluster scale) | Multi-node NVIDIA/AMD GPU clusters (Slurm/MPI) |
| **LitGPT (`Lightning-AI/litgpt`)** | `E:\jenus training repo\litgpt` | 3.92 MB | Apache 2.0 | Active (`v0.5.13`) | Single GPU to multi-node FSDP |
| **nanoGPT (`karpathy/nanoGPT`)** | `E:\jenus training repo\nanoGPT` | 1.00 MB | MIT | **Deprecated** (`README.md` Nov 2025 update points to `nanochat`) | Educational / 1-8 GPUs |
| **Transformers (`huggingface/transformers`)** | `E:\jenus training repo\transformers` | 112.84 MB | Apache 2.0 | Active (`v5.x`) | CPU, single GPU (Colab T4/L4/A100), clusters |

---

## 1. What Each Repository Does

1. **OLMo (`allenai/OLMo`)**
   - Full open-science pretraining codebase from Ai2 (`olmo/`, `hf_olmo/`, `configs/`, `evaluation/`, `inference/`).
   - Implements two-stage pretraining (`olmo-mix-1124` followed by `dolmino-mix-1124`), streaming HTTP data loading, and intermediate checkpoint export to Hugging Face format (`OLMo-2 1B`, `7B`, `13B`, `32B`).
   - Dependency highlights (`pyproject.toml`): `torch>=2.1`, `numpy<2`, `ai2-olmo-core>=1.8.0`, `boto3`, `google-cloud-storage`, `smashed[remote]`.

2. **GPT-NeoX (`EleutherAI/gpt-neox`)**
   - Large-scale autoregressive pretraining framework built on NVIDIA Megatron-LM + EleutherAI's `DeeperSpeed` fork (`megatron/`, `deepy.py`, `train.py`, `prepare_data.py`).
   - Built for training multi-billion parameter models from scratch across clusters using 3D parallelism (tensor, pipeline, data + DeepSpeed ZeRO), fused CUDA/AMD kernels, rotary/ALiBi embeddings, and `lm-evaluation-harness`.
   - `README.md` explicitly warns: *"If you are not looking to train models with billions of parameters from scratch, this is likely the wrong library to use."*

3. **LitGPT (`Lightning-AI/litgpt`)**
   - Clean, "no-abstraction" single-file PyTorch + Lightning Fabric implementations of 20+ open LLMs (`Llama 3.x`, `Qwen2.5`, `Gemma 2`, `Phi-4`, etc.).
   - Provides unified YAML recipes and CLI workflows (`litgpt pretrain`, `finetune`, `finetune_lora`, `evaluate`, `chat`, `serve`) with FSDP, Flash Attention, and `bitsandbytes` LoRA/QLoRA.
   - `pyproject.toml` pins `lightning>=2.6.1`, `torch>=2.7`, and in `[extra]` caps `transformers>=4.51.3,<4.57` and `datasets>=2.18,<4`.

4. **nanoGPT (`karpathy/nanoGPT`)**
   - Minimalist ~300-line GPT implementation (`model.py`) and training loop (`train.py`, `sample.py`) using pure PyTorch + `tiktoken` + `torch.nn.functional.scaled_dot_product_attention` + DDP.
   - Ideal for learning exact transformer mechanics (embeddings, causal attention, weight tying, gradient accumulation, cosine LR decay) and small experiments (`shakespeare_char` or GPT-2 weight loading).

5. **Hugging Face Transformers (`huggingface/transformers`)**
   - Universal model-definition, tokenization, multimodal processing (text, vision, audio, video), training (`Trainer`), and inference framework.
   - Integrates seamlessly with `accelerate`, `peft` (LoRA/QLoRA), `trl` (SFT/DPO), `bitsandbytes` (4-bit/8-bit), `datasets`, and `safetensors`.

---

## 2. Which Components Can Work Together

- **Hugging Face Transformers + PEFT + TRL + Accelerate + BitsAndBytes + Datasets + Safetensors:** Native, first-class interoperability in one Python environment. Supports loading Qwen3 / Qwen2.5 / OLMo-2 / Llama checkpoints, 4-bit NF4 QLoRA on Google Colab T4 (15–16 GB VRAM), SFTTrainer, checkpoint resume, and exporting merged or adapter weights for FastAPI inference.
- **OLMo 2 Checkpoints + Transformers:** OLMo 2 pretrained/instruct weights (`allenai/OLMo-2-0425-1B`, `allenai/OLMo-2-1124-7B`) are published directly in Hugging Face format and load natively in `transformers`.
- **nanoGPT / `legacy_v1` Concepts + PyTorch:** Useful as standalone educational code or micro-experiments for Phase 5 continued-pretraining concepts without polluting the production runtime.
- **LitGPT + Hugging Face Weights:** LitGPT converts HF checkpoints (`litgpt convert_from_hf`) and exports back (`litgpt convert_to_hf`), though its Python runtime must be kept isolated when using `transformers>=5.x`.

---

## 3. Which Components Overlap

| Capability | Overlapping Repos | Winner for Jenus AI |
|---|---|---|
| Model Definitions | `OLMo`, `GPT-NeoX`, `LitGPT`, `nanoGPT`, `Transformers` | **Transformers** (broadest multimodal & multilingual support) |
| LoRA / QLoRA Fine-Tuning | `LitGPT` vs `Transformers + PEFT + TRL + BitsAndBytes` | **Transformers + PEFT + TRL** (no version lock against HF v5/datasets v4) |
| Tokenizers | `nanoGPT` (`tiktoken`), `LitGPT` (`tokenizers`), `Transformers` (`AutoTokenizer`) | **Transformers (`tokenizers` + `sentencepiece`)** |
| Pretraining Loop | `OLMo`, `GPT-NeoX`, `LitGPT`, `nanoGPT` | **Transformers Trainer** (for small/medium Colab continued pretraining) + **`LitGPT`** (optional standalone recipe reference) |
| Inference / Serving | `OLMo/inference`, `GPT-NeoX/generate.py`, `LitGPT/serve`, `Transformers` | **Transformers + FastAPI** (or `llama.cpp`/GGUF later for Core i3 CPU offline fallback) |

---

## 4. Best Framework for Pretraining (and Continued Pretraining)

- **At cluster scale (10B+ tokens from scratch):** `OLMo-core` or `GPT-NeoX` (8x–64x A100/H100 clusters) — **impossible on free Colab T4**.
- **For Jenus AI on Google Colab (T4 / L4 / A100):** **Hugging Face `transformers` + `accelerate` (`Trainer` causal LM)** for **Continued Pretraining** on a chosen open-weight base model (e.g., 1.5B–4B), plus **`nanoGPT` / `legacy_v1`** solely for small (<50M) from-scratch educational runs. **`LitGPT`** is the strongest secondary option if running dedicated YAML pretraining recipes in an isolated Colab venv.

---

## 5. Best Framework for Fine-Tuning

- **Winner: `Hugging Face Transformers` + `PEFT` + `TRL` (`SFTTrainer`) + `BitsAndBytes` + `Accelerate`.**
- Why: Works out-of-the-box on a single free Colab T4 (15–16 GB VRAM) using 4-bit NF4 QLoRA, gradient checkpointing, fp16/bf16 auto-selection, and direct compatibility with newer multilingual/reasoning models (like `Qwen3` and `OLMo-2`).

---

## 6. Best Framework for Inference

- **Winner: `Hugging Face Transformers` behind `FastAPI` (running on Colab GPU via secure tunnel, or lightweight CPU fallback locally).**
- Why: Reuses the exact same `AutoModelForCausalLM` / `PeftModel` / `AutoTokenizer` / `TextIteratorStreamer` stack used during training—zero format conversion friction, full streaming support, and easy swap between base models and LoRA adapters. (For future Core i3 CPU-only local inference, exporting merged weights to GGUF via `llama.cpp` is a clean expansion path.)

---

## 7. Which Components Should Remain Separate

1. **`GPT-NeoX` (`E:\jenus training repo\gpt-neox`):** Must remain **completely separate** (reference only). Its `DeeperSpeed` fork, `mpi4py`, `datasets<3.0.0`, `numpy<2.0`, and `peft==0.9.0` pins directly break modern Colab/Hugging Face environments.
2. **`OLMo` (`E:\jenus training repo\OLMo`):** Keep separate (reference only) because it pins `numpy<2` and `ai2-olmo-core` for 8-GPU distributed runs.
3. **`LitGPT` (`E:\jenus training repo\litgpt`):** Keep separate from the main runtime (or install in its own dedicated Colab virtualenv if used) because `litgpt[extra]` caps `transformers<4.57` and `datasets<4`, whereas modern environments use `transformers>=5.x` and `datasets>=4.x`.
4. **`nanoGPT` (`E:\jenus training repo\nanoGPT`) & `legacy_v1/`:** Keep separate as standalone educational/from-scratch reference scripts.

---

## 8. Outdated or Incompatible Repositories

- **`nanoGPT` — Explicitly Deprecated:** Its `README.md` (Nov 2025 note) states it is *"now very old and deprecated"* and succeeded by `nanochat`. Still valuable for reading clean transformer code, not for building modern production chatbots.
- **`OLMo` (`allenai/OLMo`) — Explicitly Out of Date / Inactive:** Its `README.md` banner states *"This repository is out of date with our more recent releases and is no longer active"* and redirects to `allenai/OLMo-core`.
- **`GPT-NeoX` — Incompatible with Single-GPU/Local Windows Stack:** Requires Linux, MPI/Slurm, `DeeperSpeed`, `datasets<3.0.0`, and multi-GPU nodes; incompatible with Windows Core i3 local dev and suboptimal for single free Colab T4 fine-tuning.
- **`LitGPT` — Partially Incompatible Version Pins:** Actively maintained (`v0.5.13`), but `litgpt[extra]` upper-bounds `transformers<4.57` and `datasets<4`, making it incompatible in the same environment as `transformers 5.5.4` + `datasets 4.8.5`.

---

## Selected Coherent Architecture for Jenus AI

1. **Core Runtime (Colab + Local):** `PyTorch` + `Hugging Face Transformers` + `Datasets` + `Tokenizers` + `Safetensors` (+ `Accelerate` + `PEFT` + `TRL` + `BitsAndBytes` on Colab GPU).
2. **Research Reference Isolation:** All 5 upstream repos live in `E:\jenus training repo\` (zero installation pollution in `E:\jenus Ai`).
3. **Hardware-Split Execution:**
   - **Local Core i3 (7.74 GB RAM, no GPU):** Code authoring, dataset validation/cleaning (small/streaming), FAISS RAG index & PDF/DOCX/CSV/MD ingestion, FastAPI server, React UI, GitHub sync.
   - **Google Colab Free GPU (T4 15–16 GB / L4 / A100):** Continued pretraining, QLoRA/LoRA SFT, evaluation benchmarks, and optional remote GPU inference endpoint for the local chatbot UI.
