# Jenus AI — Coherent System Architecture (Powered by Scryvian AI)

## Architectural Principles

1. **Single Coherent ML Stack:** Built on `Hugging Face Transformers + PEFT + TRL + Accelerate + BitsAndBytes + Safetensors`, informed by `OLMo` (data provenance & open configs), `LitGPT` (clean YAML recipe layout), and `nanoGPT` (transparent training math), without forcing conflicting cluster frameworks (`GPT-NeoX`, `DeeperSpeed`, `OLMo` 8-GPU runner) into one runtime.
2. **Compute Split (Core i3 PC vs Google Colab GPU):**
   - **Local PC (`E:\jenus Ai`):** Lightweight control plane (code, dataset QC, FAISS RAG, FastAPI backend, React frontend, unit tests). Caches routed to `E:\jenus Ai\.cache\`.
   - **Google Colab GPU:** Heavy compute plane (pretrained weight loading, continued pretraining, QLoRA/LoRA SFT, evaluation benchmarks, remote GPU inference).
3. **Identity & Knowledge Decoupling:**
   - Base weights = general language, math, coding, multilingual & reasoning foundation.
   - Custom Identity Layer (`chatbot/configuration/`) = Jenus / Scryvian AI persona, system prompt, response style, and tool rules.
   - Personal Knowledge Layer (`rag/`) = FAISS local vector DB with explicit document attribution (never retrained per document upload).

---

## High-Level Data & Control Flow

```mermaid
flowchart LR
    PC["Local Core i3 PC (E:\\jenus Ai)"] -->|GitHub push| GH["GitHub Repo"]
    GH -->|git pull in Colab| Colab["Google Colab GPU (T4 / L4 / A100)"]
    Colab -->|Save checkpoints & logs| GDrive["Google Drive (Persistent)"]
    Colab -->|Optional inference URL| API["FastAPI Backend (Local PC)"]
    Docs["User Uploads (PDF, TXT, DOCX, CSV, MD)"] --> RAG["Local RAG (Chunk + Embed + FAISS)"]
    RAG -->|Retrieved Context + Citations| API
    Identity["Jenus / Scryvian AI Config"] --> API
    API -->|SSE Streaming| UI["React Chatbot UI"]
```

---

## Module Boundaries (Modular Expansion Ready)

| Layer | Directory | Responsibility | Runs On |
|---|---|---|---|
| **Environment** | `environment/` | Hardware detection, adaptive pip install, C-drive cleanup scripts | Both (PC & Colab) |
| **Research Refs** | `E:\jenus training repo\` | Shallow clones of OLMo, GPT-NeoX, LitGPT, nanoGPT, Transformers | Reference only |
| **Model Registry** | `models/` | Base model specs, YAML training configs, adapter/checkpoint metadata | Colab (weights) / PC (configs) |
| **Dataset Pipeline** | `datasets/` | Licensed ingestion, cleaning, dedup, language detect, train/val/test split, dashboard | PC (prep/QC) & Colab (large) |
| **Training** | `training/` | Separate Continued Pretraining & SFT/QLoRA pipelines + checkpoint resume | Colab GPU |
| **Evaluation** | `evaluation/` | Baseline vs Fine-Tuned benchmarks (QA, Bengali, Math, Code, Hallucination, Latency) | Colab GPU / PC |
| **RAG Engine** | `rag/` | Document parsing, chunking, embeddings, FAISS store, citation grounding | Local PC |
| **Chatbot App** | `chatbot/` | FastAPI server (streaming, history, Jenus identity) + React frontend | Local PC (+ Colab inference URL) |
