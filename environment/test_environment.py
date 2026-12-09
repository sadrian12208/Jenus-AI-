"""Unit tests for Phase 2 environment inspection and adaptive dependency installer."""

import sys
import unittest
from pathlib import Path

ENV_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ENV_DIR))

from environment_check import inspect_environment, recommend_training_profile  # noqa: E402
from install_dependencies import diagnose_pip_failure, select_packages  # noqa: E402


class TestEnvironmentSetup(unittest.TestCase):
    def test_inspect_environment_structure(self):
        report = inspect_environment(ENV_DIR.parent)
        self.assertIn("cpu", report)
        self.assertIn("ram", report)
        self.assertIn("disk", report)
        self.assertIn("torch", report)
        self.assertIn("packages", report)
        self.assertIn("recommended_profile", report)
        self.assertGreater(report["disk"]["total_gb"], 0)

    def test_gpu_profile_adaptation(self):
        t4 = recommend_training_profile(
            {"gpus": [{"name": "Tesla T4", "vram_total_gb": 15.0}]},
            {"devices": [{"name": "Tesla T4", "vram_total_gb": 15.0}], "bf16_supported": False},
        )
        self.assertEqual(t4["profile"], "colab_t4_or_16gb")
        self.assertEqual(t4["precision"], "fp16")
        self.assertTrue(t4["qlora_supported"])

        l4 = recommend_training_profile(
            {"gpus": [{"name": "NVIDIA L4", "vram_total_gb": 22.5}]},
            {"devices": [{"name": "NVIDIA L4", "vram_total_gb": 22.5}], "bf16_supported": True},
        )
        self.assertEqual(l4["profile"], "colab_l4")
        self.assertEqual(l4["precision"], "bf16")

        a100 = recommend_training_profile(
            {"gpus": [{"name": "NVIDIA A100-SXM4-40GB", "vram_total_gb": 40.0}]},
            {"devices": [{"name": "NVIDIA A100-SXM4-40GB", "vram_total_gb": 40.0}], "bf16_supported": True},
        )
        self.assertEqual(a100["profile"], "colab_a100")
        self.assertEqual(a100["precision"], "bf16")

        cpu = recommend_training_profile({"gpus": []}, {"devices": [], "bf16_supported": False})
        self.assertEqual(cpu["profile"], "local_cpu_only")
        self.assertFalse(cpu["qlora_supported"])

    def test_select_packages_local_skips_bitsandbytes(self):
        fake_report = {
            "is_colab": False,
            "torch": {"devices": []},
            "nvidia_smi": {"gpus": []},
        }
        pkgs, notes = select_packages(fake_report, mode="local")
        self.assertFalse(any(p.startswith("bitsandbytes") for p in pkgs))
        self.assertTrue(any(p.startswith("fastapi") for p in pkgs))
        self.assertTrue(any("Local CPU-only" in n for n in notes))

    def test_select_packages_colab_t4_includes_qlora_and_skips_flash_attn(self):
        fake_report = {
            "is_colab": True,
            "torch": {"devices": [{"name": "Tesla T4", "vram_total_gb": 15.0}]},
            "nvidia_smi": {"gpus": [{"name": "Tesla T4", "vram_total_gb": 15.0}]},
        }
        pkgs, notes = select_packages(fake_report, mode="colab")
        self.assertTrue(any(p.startswith("bitsandbytes") for p in pkgs))
        self.assertTrue(any(p.startswith("peft") for p in pkgs))
        self.assertTrue(any("T4" in n for n in notes))

    def test_diagnose_pip_failure_rules(self):
        msg_bnb = diagnose_pip_failure("bitsandbytes", "ERROR: bitsandbytes unsupported on Windows without CUDA")
        self.assertIn("CUDA GPU runtime", msg_bnb)

        msg_fa = diagnose_pip_failure("flash-attn", "RuntimeError: flash_attn failed: nvcc was not found")
        self.assertIn("sm_80+", msg_fa)

        msg_wheel = diagnose_pip_failure("foo", "ERROR: No matching distribution found for foo==9.9")
        self.assertIn("No prebuilt wheel", msg_wheel)


if __name__ == "__main__":
    unittest.main(verbosity=2)
