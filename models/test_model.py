"""Unit tests for Phase 3 Jenus from-scratch model architecture & configurations."""

import tempfile
import unittest
from pathlib import Path

import torch

import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.jenus_model import JenusConfig, JenusForCausalLM, estimate_memory_gb  # noqa: E402


class TestJenusModelArchitecture(unittest.TestCase):
    def test_yaml_configs_and_meta_parameter_counts(self):
        cfg_dir = PROJECT_ROOT / "models" / "configurations"

        c125 = JenusConfig.from_yaml(cfg_dir / "jenus_125m.yaml")
        c280 = JenusConfig.from_yaml(cfg_dir / "jenus_280m.yaml")
        c350 = JenusConfig.from_yaml(cfg_dir / "jenus_350m.yaml")
        c1b = JenusConfig.from_yaml(cfg_dir / "jenus_1b.yaml")

        m125 = estimate_memory_gb(c125, batch_size=4, seq_len=1024)
        m280 = estimate_memory_gb(c280, batch_size=2, seq_len=1024)
        m350 = estimate_memory_gb(c350, batch_size=2, seq_len=1024)
        m1b = estimate_memory_gb(c1b, batch_size=1, seq_len=1024)

        self.assertGreater(m125["parameters_millions"], 120.0)
        self.assertLess(m125["parameters_millions"], 135.0)
        self.assertLess(m125["total_training_vram_est_gb"], 10.0)

        self.assertGreater(m280["parameters_millions"], 275.0)
        self.assertLess(m280["parameters_millions"], 290.0)
        self.assertLess(m280["total_training_vram_est_gb"], 10.0)  # Safe on T4 15-16GB

        self.assertGreater(m350["parameters_millions"], 330.0)
        self.assertLess(m350["parameters_millions"], 370.0)

        self.assertGreater(m1b["parameters_millions"], 1000.0)
        self.assertLess(m1b["parameters_millions"], 1150.0)

    def test_forward_backward_grad_checkpoint_and_generate(self):
        cfg = JenusConfig(
            name="jenus-unit-tiny",
            vocab_size=512,
            d_model=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            intermediate_size=192,
            max_seq_len=64,
            gradient_checkpointing=True,
        )
        model = JenusForCausalLM(cfg)
        self.assertIs(model.lm_head.weight, model.tok_emb.weight)

        x = torch.randint(0, cfg.vocab_size, (2, 16))
        model.train()
        logits, loss = model(x, labels=x)
        self.assertEqual(tuple(logits.shape), (2, 16, cfg.vocab_size))
        self.assertIsNotNone(loss)
        loss.backward()
        self.assertIsNotNone(model.tok_emb.weight.grad)

        out = model.generate(x[:, :4], max_new_tokens=6, temperature=0.0)
        self.assertEqual(tuple(out.shape), (2, 10))
        # generate() restores the caller's training mode so mid-training sampling is safe
        self.assertTrue(model.training)

    def test_save_and_load_checkpoint_roundtrip(self):
        cfg = JenusConfig(
            name="jenus-ckpt-test",
            vocab_size=256,
            d_model=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            intermediate_size=192,
            max_seq_len=32,
        )
        model = JenusForCausalLM(cfg)
        model.eval()
        x = torch.randint(0, cfg.vocab_size, (1, 8))
        with torch.no_grad():
            expected_logits, _ = model(x)

        with tempfile.TemporaryDirectory() as tmpdir:
            model.save_checkpoint(tmpdir, extra_state={"step": 42})
            loaded = JenusForCausalLM.load_checkpoint(tmpdir)
            loaded.eval()
            with torch.no_grad():
                actual_logits, _ = loaded(x)
            self.assertTrue(torch.allclose(expected_logits, actual_logits, atol=1e-6))


if __name__ == "__main__":
    unittest.main(verbosity=2)
