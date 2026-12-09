# Jenus-AI- (Powered by Scryvian AI)

My own open-source AI model ecosystem built from scratch (`Jenus-v0-280M` primary architecture, scaling roadmap to `350M` and `1B`), trained on publicly available open datasets using Google Colab GPU, local FAISS RAG, and a FastAPI + React chatbot interface.

Licensed under the [Apache License 2.0](LICENSE).

## Hardware Split Strategy (Local Core i3 PC vs Google Colab GPU)

| Workload | Where It Runs | Reason |
|---|---|---|
| Code editing, git sync, dataset scripts, unit tests | Local PC (`E:\jenus Ai`) | Lightweight on Core i3 + 8 GB RAM |
| FastAPI chatbot backend, React UI, local FAISS RAG | Local PC (`E:\jenus Ai`) | Uses local CPU or connects to Colab inference endpoint |
| Model weights download, pretraining, SFT, evaluation | Google Colab GPU (T4 / L4 / A100) | Heavy compute & VRAM offloaded from local PC |
| Five research reference repositories | `E:\jenus training repo` | Isolated outside `E:\jenus Ai` for easy one-folder deletion |

## GitHub & Google Colab Sync

- **Repository:** `https://github.com/sadrian12208/Jenus-AI-`
- **Colab Setup Notebook:** Open `environment/setup_environment.ipynb` in Google Colab, set runtime to **T4 GPU**, and run all cells to sync code, mount Google Drive checkpoints, and install GPU-adapted dependencies.
- **Direct Colab Link (Phase 2 Setup):** `https://colab.research.google.com/github/sadrian12208/Jenus-AI-/blob/main/environment/setup_environment.ipynb`
- **Direct Colab Link (Phase 3 Model Analysis):** `https://colab.research.google.com/github/sadrian12208/Jenus-AI-/blob/main/notebooks/02_model_analysis.ipynb`
- **Direct Colab Link (Phase 4 Dataset Preparation):** `https://colab.research.google.com/github/sadrian12208/Jenus-AI-/blob/main/notebooks/03_dataset_preparation.ipynb`

## C: Drive Protection & 1-Click Cleanup

- Local pip, Hugging Face (`HF_HOME`), and PyTorch (`TORCH_HOME`) caches are routed to `E:\jenus Ai\.cache\` by `environment/install_dependencies.py`.
- All external folders and any C: drive changes are tracked in [CHANGE_AND_CLEANUP_LOG.md](documentation/CHANGE_AND_CLEANUP_LOG.md).
- Run `environment\cleanup_jenus_artifacts.bat` (or `cleanup_jenus_artifacts.ps1`) anytime to inspect storage or clean external repos/caches in one click.

## Quick Commands

```bash
# Inspect hardware & installed packages
python environment/environment_check.py

# Preview hardware-adapted installation without downloading
python environment/install_dependencies.py --dry-run

# Install local chatbot/RAG tools (CPU-only safe)
python environment/install_dependencies.py --mode local

# Run Phase 2, Phase 3 & Phase 4 verification tests
python -m unittest environment/test_environment.py models/test_model.py data_pipeline/test_pipeline.py -v
```

## Phase Progress

- **Phase 1 (Complete):** Five-repository cloning (`E:\jenus training repo`) and architecture analysis (`documentation/repository_comparison.md`, `documentation/architecture.md`).
- **Phase 2 (Complete):** `environment/environment_check.py`, `environment/install_dependencies.py`, `environment/setup_environment.ipynb`, `requirements.txt`, and cleanup utilities.
- **Phase 3 (Complete):** Custom from-scratch `JenusForCausalLM` (`models/jenus_model.py`), `Jenus-v0-280M` primary config (`models/configurations/jenus_280m.yaml`) + `350M`/`1B` scaling configs, `documentation/model_selection.md`, `notebooks/02_model_analysis.ipynb`, and verified unit tests.
- **Phase 4 (Complete):** 19-category licensed dataset registry (`datasets/registry.yaml`), `data_pipeline/pipeline.py` (JSONL/CSV/TXT, validation, dedup, language detect, zero-leakage splits, HTML/MD/JSON dashboards), custom Byte-level BPE tokenizer trainer (`data_pipeline/tokenizer_trainer.py`), Colab streaming collector (`data_pipeline/colab_stream_prepare.py`), `notebooks/03_dataset_preparation.ipynb`, and `documentation/dataset_guide.md`.
- **Legacy v1 Backup:** Previous prototype files are safely preserved in `legacy_v1/` (see `legacy_v1/README.md`).
