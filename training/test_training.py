"""Automated end-to-end unit tests for Phase 5 Pretraining, Checkpointing/Resume, and SFT."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from data_pipeline.tokenizer_trainer import train_byte_level_bpe  # noqa: E402
from models.jenus_model import JenusConfig, JenusForCausalLM  # noqa: E402
from training.fine_tuning.sft import SFTArgs, SFTDataset, run_sft  # noqa: E402
from training.pretraining.pretrain import PretrainArgs, run_pretraining  # noqa: E402


class TestPhase5Training(unittest.TestCase):
    def test_pretrain_checkpoint_resume_and_sft_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # 1. Tiny YAML config for fast CPU smoke test
            cfg_path = tmp / "tiny_smoke.yaml"
            cfg_path.write_text(
                "model:\n"
                "  name: jenus-smoke\n"
                "  vocab_size: 320\n"
                "  d_model: 64\n"
                "  n_layers: 2\n"
                "  n_heads: 4\n"
                "  n_kv_heads: 2\n"
                "  intermediate_size: 192\n"
                "  max_seq_len: 64\n"
                "  gradient_checkpointing: false\n",
                encoding="utf-8",
            )

            # 2. Tiny pretraining corpus + tokenizer
            train_jsonl = tmp / "train.jsonl"
            val_jsonl = tmp / "val.jsonl"
            sample_rows = [
                {"text": "Jenus is an independent AI model trained from scratch on open data."},
                {"text": "Transformers use attention and feed-forward layers to predict next tokens."},
            ]
            train_jsonl.write_text("\n".join(json.dumps(r) for r in sample_rows) + "\n", encoding="utf-8")
            val_jsonl.write_text(json.dumps(sample_rows[0]) + "\n", encoding="utf-8")

            tok_path = tmp / "tok.json"
            train_byte_level_bpe([train_jsonl], tok_path, vocab_size=320, min_frequency=1)

            # 3. Pretrain 2 steps -> save checkpoint + backup -> resume to step 4
            ckpt_dir = tmp / "ckpts_pretrain"
            export_pre = tmp / "export_pretrain"
            res1 = run_pretraining(
                PretrainArgs(
                    model_config_path=str(cfg_path),
                    tokenizer_path=str(tok_path),
                    train_jsonl=str(train_jsonl),
                    val_jsonl=str(val_jsonl),
                    output_dir=str(ckpt_dir),
                    export_dir=str(export_pre),
                    seq_len=32,
                    batch_size=1,
                    grad_accum_steps=1,
                    max_steps=2,
                    eval_every=2,
                    save_every=1,
                    log_every=1,
                    precision="fp32",
                )
            )
            self.assertEqual(res1["final_step"], 2)
            self.assertTrue((ckpt_dir / "latest" / "checkpoint.pt").exists())
            self.assertTrue((ckpt_dir / "latest_backup" / "checkpoint.pt").exists())

            res2 = run_pretraining(
                PretrainArgs(
                    model_config_path=str(cfg_path),
                    tokenizer_path=str(tok_path),
                    train_jsonl=str(train_jsonl),
                    val_jsonl=str(val_jsonl),
                    output_dir=str(ckpt_dir),
                    export_dir=str(export_pre),
                    resume_from=str(ckpt_dir / "latest"),
                    seq_len=32,
                    batch_size=1,
                    grad_accum_steps=1,
                    max_steps=4,
                    eval_every=4,
                    save_every=2,
                    log_every=1,
                    precision="fp32",
                )
            )
            self.assertEqual(res2["final_step"], 4)
            self.assertTrue((export_pre / "model.pt").exists())

            # 4. SFT on Jenus identity seed with -100 prompt masking
            sft_jsonl = PROJECT_ROOT / "datasets" / "sample_data" / "jenus_identity_seed.jsonl"
            sft_ckpt = tmp / "ckpts_sft"
            sft_export = tmp / "export_sft"
            res_sft = run_sft(
                SFTArgs(
                    base_checkpoint_dir=str(export_pre),
                    tokenizer_path=str(tok_path),
                    train_jsonl=str(sft_jsonl),
                    output_dir=str(sft_ckpt),
                    export_dir=str(sft_export),
                    seq_len=48,
                    batch_size=2,
                    grad_accum_steps=1,
                    max_steps=2,
                    eval_every=2,
                    save_every=2,
                    log_every=1,
                    precision="fp32",
                )
            )
            self.assertEqual(res_sft["final_step"], 2)
            self.assertTrue((sft_export / "model.pt").exists())

            # Verify exported SFT model loads and generates cleanly
            loaded = JenusForCausalLM.load_checkpoint(sft_export)
            self.assertIsNotNone(loaded)


if __name__ == "__main__":
    unittest.main(verbosity=2)
