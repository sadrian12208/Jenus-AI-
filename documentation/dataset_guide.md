# Jenus AI — Dataset Collection, Licensing & Pipeline Guide (Phase 4)

## 1. Architecture Note: Why `data_pipeline/` + `datasets/`

- **Python Modules (`data_pipeline/`):** Holds `pipeline.py`, `tokenizer_trainer.py`, and `colab_stream_prepare.py`. Keeping Python code out of `datasets/` guarantees that Python never shadows Hugging Face's installed `datasets` library (`from datasets import load_dataset`).
- **Data Artifacts (`datasets/`):** Holds `registry.yaml`, `sample_data/`, `raw/`, `processed/`, `training/`, `validation/`, `testing/`, and `dashboard/`.

---

## 2. Licensing & Provenance Policy (19 Categories)

Every dataset candidate in [datasets/registry.yaml](../datasets/registry.yaml) tracks its **source URL**, **verified license**, and **`commercial_allowed`** flag:

- **Permissive / Attribution (`commercial_allowed: true`):**
  - `Apache-2.0` (`HuggingFaceTB/smoltalk`, `HuggingFaceTB/cosmopedia`, `OpenAssistant/oasst1`, `glaiveai/glaive-function-calling-v2`)
  - `MIT` (`openai/gsm8k`)
  - `CC-BY-4.0` (`nvidia/OpenMathInstruct-2`, `Salesforce/xlam-function-calling-60k` — gated)
  - `ODC-By-1.0` (`HuggingFaceFW/fineweb-edu`, `HuggingFaceTB/smollm-corpus`, `allenai/dolma`, `allenai/dolmino-mix-1124`)
  - `CDLA-Sharing-1.0` (`roneneldan/TinyStories`)
  - `CC-BY-SA-3.0 / GFDL` (`wikimedia/wikipedia`, `databricks/databricks-dolly-15k` — ShareAlike)
- **Non-Commercial Excluded by Default (`commercial_allowed: false`):**
  - `allenai/sciq` (`CC-BY-NC-3.0`), `camel-ai/physics` (`CC-BY-NC-4.0`), `camel-ai/chemistry` (`CC-BY-NC-4.0`). Automatically skipped unless `allow_non_commercial=True` is explicitly chosen for non-commercial research.
- **Honest Notes on Categories 17–19 (PC/MCP Control, Website Inspection, Full Agent):**
  - No lawful public dataset reproduces proprietary Claude/Cursor internals or unauthorized website reverse engineering.
  - Instead, Stage 2 pairs Apache-2.0 structured function-calling corpora (`glaiveai/glaive-function-calling-v2`) with explicit JSON tool schemas and authorized debugging tasks built in Phases 6–11.

---

## 3. Pipeline Features (`data_pipeline/pipeline.py`)

1. **Multi-Format Ingestion:** `.jsonl`, `.csv`, and `.txt` (both raw pretraining `text` and `messages` / `instruction`+`output` chat records).
2. **Validation & Cleaning:** Tracks malformed JSON/empty rows as `invalid_records`, applies Unicode NFC normalization, HTML unescaping, control-char removal, and whitespace cleanup.
3. **Quality Filtering:** Minimum/maximum character bounds, minimum word count, and repeated-line spam filtering.
4. **Script Language Detection:** Dependency-free Unicode script + stopword detector (`en`, `bn`, `hi`, `ar`, `zh`, `ja`, `ko`, `ru`, `latin`, `unknown`).
5. **Zero-Leakage Splitting:** Canonical SHA-256 deduplication runs **before** seeded train/val/test splitting (`datasets/training/<ver>/`, `datasets/validation/<ver>/`, `datasets/testing/<ver>/`).
6. **Versioning & Dashboard:** Writes `manifest.json` plus `dashboard_<ver>.json`, `dashboard_<ver>.md`, and `dashboard_<ver>.html` showing total records, tokens, language distribution, categories, duplicate %, invalid records, sources, and licenses.

---

## 4. Custom Byte-Level BPE Tokenizer (`data_pipeline/tokenizer_trainer.py`)

- Uses Hugging Face `tokenizers` Byte-level BPE (`vocab_size=32768`, special tokens `<|endoftext|>`, `<|pad|>`, `<|system|>`, `<|user|>`, `<|assistant|>`).
- Supports **lossless UTF-8 roundtrip across all languages** (English, Bengali, Arabic, Hindi, code, symbols) while Phase 4/5 initial training starts English-first on `Jenus-v0-280M` and expands to additional languages in later iterations.
