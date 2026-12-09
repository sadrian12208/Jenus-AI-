# Phase 3: Model Selection & From-Scratch Architecture Specification

## Core Decision Summary

Jenus AI starts from **zero (random initialization)** using our own open-source PyTorch implementation ([models/jenus_model.py](../models/jenus_model.py)) and trains **strictly on publicly available, openly licensed training datasets**—including the same public corpora used by true open-source projects like Ai2's OLMo (`dolma`, `olmo-mix-1124`, `dolmino-mix-1124`), Hugging Face `FineWeb-Edu`, `SmolLM-Corpus`, `Wikimedia/wikipedia`, and open chat datasets (`OpenAssistant/oasst1`, `SmolTalk`).

- **Primary Model:** **`Jenus-v0-280M`** (`models/configurations/jenus_280m.yaml`) — **281.59M parameters**, built and trained from zero on Google Colab Free T4 GPU.
- **Fast Baseline / Ablation Config:** **`Jenus-v0-125M`** (`models/configurations/jenus_125m.yaml`) — **125.85M parameters**, for rapid smoke-runs when iterating on hyperparameters.
- **Future Scaling Roadmap (Same Codebase & Tokenizer):** `Jenus-v0-280M` (Colab T4) → `Jenus-v1-350M` (Colab L4/A100) → `Jenus-v2-1B` (Future multi-GPU / A100).
- **Optional Backup / Benchmark Reference:** **`allenai/OLMo-2-0425-1B`** (`models/configurations/backup_olmo2_1b.yaml`, Apache 2.0) — **not downloaded or required by default**; documented solely as an optional open-data reference/benchmark comparison in Phase 9.

---

## Primary Model Technical Specification (`Jenus-v0-280M`)

| Attribute | Specification | Rationale |
|---|---|---|
| **Parameter Count** | **281.59M** (`d_model=1024`, `n_layers=22`, `n_heads=16`, `n_kv_heads=4`, `intermediate_size=2816`) | Stronger language modeling & chat capacity than 125M while still fitting comfortably within Colab Free T4 (15–16 GB VRAM) using FP16 + gradient checkpointing. |
| **Model Architecture** | Decoder-only Transformer with **RMSNorm + RoPE + SwiGLU + 4:1 GQA + Weight Tying + PyTorch SDPA** | Modern architecture inspired by `OLMo` & `LitGPT` (replaces older GPT-1/2 LayerNorm + learned pos embeddings + GELU for better sample efficiency and smaller KV cache). |
| **Context Length** | **2,048 tokens** max (`seq_len=1,024` recommended on T4 for initial runs) | Balances multi-turn chat + RAG chunk fitting without quadratic VRAM spikes on T4. |
| **Tokenizer Strategy** | **Custom Byte-Level BPE (`vocab_size=32,768`)** | Byte-level BPE encodes **every UTF-8 language** (English, Bengali, Arabic, Hindi, etc.) with zero `<unk>` failures, while training starts English-first for fast convergence and scales cleanly to multilingual data later. |
| **Training Data Transparency** | **100% Public & Auditable** | Zero opaque/private weights. Every token comes from logged public datasets with verified licenses (Phase 4). |
| **Available Checkpoints** | Self-generated (`model.pt` + `config.json`) saved to Google Drive every N steps | Supports interrupted Colab session recovery across multiple free GPU sessions. |
| **License** | Your own code + Apache-2.0 / MIT / ODC-By / CC-BY-4.0 public data | Full ownership and commercial/research freedom with clean attribution. |
| **Fine-Tuning Support** | Full SFT or LoRA/PEFT-compatible linear projections | Full-parameter SFT of 280M fits comfortably in ~5–7 GB VRAM on T4. |

---

## GPU Memory & Colab Hardware Fit

Measured static/estimated training memory (`meta` device parameter count + `estimate_memory_gb` with FP16 mixed precision + AdamW + gradient checkpointing at `seq_len=1024`):

| Model Tier | Parameters | FP16 Weights | Est. Training VRAM (with Grad Ckpt) | Target Hardware |
|---|---:|---:|---:|---|
| **Jenus-v0-280M (Primary)** | **281.59M** | **0.524 GB** | **5.064 GB** (`bs=2`, + ~1–2 GB CUDA overhead) | **Colab Free T4 (15–16 GB)** — comfortable fit across iterative sessions |
| *Jenus-v0-125M (Fast Baseline)* | 125.85M | 0.234 GB | 2.485 GB (`bs=4`) | Colab Free T4 — ~2.2x faster per token for quick tests |
| *Jenus-v1-350M (Scale-Up)* | 347.13M | 0.647 GB | 6.632 GB (`bs=2`, `seq_len=1024`) | Colab L4 (24 GB) / A100 / tight T4 |
| *Jenus-v2-1B (Future)* | 1059.15M | 1.973 GB | 19.130 GB (`bs=1`) | Colab A100 (40–80 GB) / Multi-GPU |
| *Optional Backup: OLMo-2 1B* | ~1.1B | ~2.2 GB | ~10–14 GB (4-bit QLoRA) / ~24 GB+ (full) | Colab T4 (QLoRA) / L4 / A100 |

---

## Honest Capabilities & Iterative Training Plan

1. **Multi-Session Colab Training Reality (`281.59M`):**
   - Training a ~282M model from zero requires reading billions of tokens over multiple resumed Colab sessions (saved persistently in Google Drive).
   - **Stage 1 (English Chat Baseline):** Pretrain from 0 on public educational/web text (`FineWeb-Edu`, `SmolLM-Corpus`/`Cosmopedia`, `Dolma`/`Dolmino` public subset, `Wikipedia`), then run SFT on public dialogue/instruction data (`SmolTalk`, `OpenAssistant/oasst1`).
   - **Stage 2 (Domain & Tool Expansion):** Add curated Math/Physics/Programming public corpora + local FAISS RAG (Phase 8) + tool/file control modules (Phase 6/7/11).
   - **Stage 3 (All-Language & Scale-Up):** Add multilingual corpora (Bengali, Arabic, Hindi, etc.) using the already UTF-8-ready Byte-level BPE tokenizer, and scale to `350M` / `1B` as compute grows.

---

## Why `allenai/OLMo-2-0425-1B` is Kept Only as Optional Backup

- Unlike open-weight-only models, `OLMo-2` releases **code + weights + full training datasets (`olmo-mix-1124`, `dolmino-mix-1124`)** under Apache 2.0 (`4096` context).
- By default, **we do not download or use OLMo-2's pretrained weights**. We use its open data design to train our own `Jenus-v0-280M`, and keep `backup_olmo2_1b.yaml` strictly as an optional benchmark/fallback in Phase 9.
