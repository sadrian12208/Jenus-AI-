"""Automated unit tests for Phase 4 dataset pipeline, dashboard, registry, and BPE tokenizer."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Append at end so third-party Hugging Face `datasets` is never shadowed
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from data_pipeline.pipeline import (  # noqa: E402
    DatasetPipeline,
    PipelineConfig,
    detect_language,
    load_registry,
)
from data_pipeline.tokenizer_trainer import JenusBPEWrapper, train_byte_level_bpe  # noqa: E402


class TestDatasetPipelineAndTokenizer(unittest.TestCase):
    def test_hf_datasets_package_not_shadowed(self):
        import datasets as hf_datasets

        self.assertTrue(hasattr(hf_datasets, "load_dataset"))

    def test_registry_covers_19_categories(self):
        reg = load_registry(PROJECT_ROOT / "datasets" / "registry.yaml")
        cats = reg.get("categories", [])
        self.assertEqual(len(cats), 19)
        nc_sources = [
            s for c in cats for s in c.get("sources", []) if not s.get("commercial_allowed", True)
        ]
        self.assertGreaterEqual(len(nc_sources), 3)

    def test_language_detection_scripts(self):
        self.assertEqual(detect_language("The transformer architecture uses attention mechanisms."), "en")
        self.assertEqual(detect_language("বাংলা ভাষায় এআই মডেল তৈরি করা হচ্ছে।"), "bn")
        self.assertEqual(detect_language("مرحبا بكم في نموذج الذكاء الاصطناعي"), "ar")
        self.assertEqual(detect_language("यह एक खुला स्रोत भाषा मॉडल है"), "hi")

    def test_end_to_end_pipeline_cleaning_dedup_splits_and_dashboard(self):
        sample_dir = PROJECT_ROOT / "datasets" / "sample_data"
        inputs = [
            sample_dir / "demo_corpus.jsonl",
            sample_dir / "demo_qa.csv",
            sample_dir / "demo_notes.txt",
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            cfg = PipelineConfig(
                version="v_test",
                allow_non_commercial=False,
                train_ratio=0.70,
                val_ratio=0.15,
                test_ratio=0.15,
                seed=123,
            )
            metrics = DatasetPipeline(cfg).process_files(inputs, output_root=tmp_path)

            # Verify invalid, duplicate, and license filtering actually happened
            self.assertGreaterEqual(metrics["invalid_records"], 2)  # blank text + malformed JSON
            self.assertEqual(metrics["duplicate_records_removed"], 1)
            self.assertEqual(metrics["license_filtered_records"], 1)  # CC-BY-NC physics row skipped
            self.assertGreater(metrics["duplicate_percentage"], 0.0)

            # Verify strict separation & zero leakage between train/val/test
            train_file = tmp_path / "training" / "v_test" / "training.jsonl"
            val_file = tmp_path / "validation" / "v_test" / "validation.jsonl"
            test_file = tmp_path / "testing" / "v_test" / "testing.jsonl"
            self.assertTrue(train_file.exists())
            self.assertTrue(val_file.exists())
            self.assertTrue(test_file.exists())

            def read_texts(path: Path) -> set[str]:
                with open(path, "r", encoding="utf-8") as fh:
                    return {json.loads(line)["text"] for line in fh if line.strip()}

            t_set, v_set, te_set = read_texts(train_file), read_texts(val_file), read_texts(test_file)
            self.assertEqual(len(t_set & v_set), 0)
            self.assertEqual(len(t_set & te_set), 0)
            self.assertEqual(len(v_set & te_set), 0)
            self.assertEqual(len(t_set) + len(v_set) + len(te_set), metrics["total_records"])

            # Verify manifest & dashboard artifacts
            self.assertTrue((tmp_path / "processed" / "v_test" / "manifest.json").exists())
            self.assertTrue((tmp_path / "dashboard" / "metrics_v_test.json").exists())
            self.assertTrue((tmp_path / "dashboard" / "dashboard_v_test.md").exists())
            self.assertTrue((tmp_path / "dashboard" / "dashboard_v_test.html").exists())

            # Train small Byte-level BPE tokenizer on processed clean data & verify lossless multilingual roundtrip
            tok_out = tmp_path / "jenus_bpe_test.json"
            all_clean = tmp_path / "processed" / "v_test" / "all_clean.jsonl"
            train_byte_level_bpe([all_clean], tok_out, vocab_size=512, min_frequency=1)

            bpe = JenusBPEWrapper(tok_out)
            self.assertGreaterEqual(bpe.vocab_size, 256)
            for sample_text in [
                "Hello Jenus! Testing English and Python def f(x): return x + 1.",
                "বাংলা টেক্সট এবং কোড সাপোর্ট",
                "مرحبا",
            ]:
                ids = bpe.encode(sample_text, add_eos=True)
                self.assertEqual(ids[-1], bpe.eos_id)
                decoded = bpe.decode(ids, skip_special_tokens=True)
                self.assertEqual(decoded, sample_text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
