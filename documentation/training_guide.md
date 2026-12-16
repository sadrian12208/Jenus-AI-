# Jenus AI — Training & Colab Recovery Guide (Phase 5)

## 1. Two Separate Workflows
1. **Pretraining (`training/pretraining/pretrain.py`):** Trains `Jenus-v0-280M` from random weights (`0`) on raw public text (`Wikipedia`, `FineWeb-Edu`, `Dolma`, `Gutenberg`), or continues pretraining from a saved checkpoint.
2. **Supervised Fine-Tuning (`training/fine_tuning/sft.py`):** Loads your pretrained `Jenus-v0-280M` checkpoint and fine-tunes it on human-written Q&A + `datasets/sample_data/jenus_identity_seed.jsonl` using `-100` prompt masking so loss is computed only on `<|assistant|>` responses.

## 2. Safe Checkpointing & Interrupted Colab Recovery
- `training/checkpoint_manager.py` saves numbered checkpoints (`step_0000200/`) and backs up `latest/` to `latest_backup/` before updating `latest/`, so a working checkpoint is never overwritten without a backup.
- If a Google Colab session disconnects, open `notebooks/04_initial_training.ipynb` (or `05_fine_tuning.ipynb`), set `RESUME = True`, and run again—training resumes cleanly from the exact saved step and optimizer state.
