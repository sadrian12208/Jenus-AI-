"""
Jenus AI - Public Dataset Streaming Collector (Designed for Google Colab / Stage-Based Curation)
Streams licensed public datasets from Hugging Face without downloading terabytes locally,
writes standardized raw JSONL under datasets/raw/, and runs DatasetPipeline to create
clean, deduplicated, versioned train/validation/test splits and dashboards.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

# Append PROJECT_ROOT at end of sys.path so third-party `datasets` (Hugging Face) is never shadowed
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from datasets import load_dataset as hf_load_dataset  # noqa: E402

from data_pipeline.pipeline import DatasetPipeline, PipelineConfig, load_registry  # noqa: E402
from data_pipeline.tokenizer_trainer import JenusBPEWrapper, train_byte_level_bpe  # noqa: E402


def _extract_hf_row(row: dict[str, Any], category: str, source: str, license_name: str, commercial_ok: bool) -> dict[str, Any] | None:
    """Normalize common Hugging Face dataset schemas into Jenus raw JSONL records."""
    base = {
        "category": category,
        "source": source,
        "license": license_name,
        "commercial_allowed": commercial_ok,
    }
    if "messages" in row and isinstance(row["messages"], list):
        return {**base, "messages": row["messages"]}
    if "question" in row and "answer" in row:
        return {**base, "instruction": str(row["question"]), "output": str(row["answer"])}
    if "instruction" in row and ("output" in row or "response" in row):
        return {
            **base,
            "instruction": str(row["instruction"]),
            "input": str(row.get("input", "")),
            "output": str(row.get("output") or row.get("response") or ""),
        }
    if "problem" in row and "generated_solution" in row:
        return {**base, "instruction": str(row["problem"]), "output": str(row["generated_solution"])}
    if "prompt" in row and "completion" in row:
        return {**base, "instruction": str(row["prompt"]), "output": str(row["completion"])}
    if "text" in row and isinstance(row["text"], str):
        return {**base, "text": row["text"]}
    return None


def stream_stage_datasets(
    registry_path: Path,
    raw_out_dir: Path,
    stage: str = "stage_1_english_chat",
    max_per_source: int = 5000,
    allow_non_commercial: bool = False,
) -> list[Path]:
    """Stream samples for the requested stage, enforcing registry license policy."""
    registry = load_registry(registry_path)
    raw_out_dir.mkdir(parents=True, exist_ok=True)
    written_files: list[Path] = []
    seen_sources: set[tuple[str, str]] = set()

    for cat in registry.get("categories", []):
        if stage != "all" and cat.get("stage") != stage:
            continue
        cat_name = cat["name"]
        for src in cat.get("sources", []):
            ds_id = src["dataset_id"]
            subset = src.get("subset", "default")
            commercial_ok = bool(src.get("commercial_allowed", True))
            if not allow_non_commercial and not commercial_ok:
                print(f"[SKIP non-commercial] {ds_id} ({src.get('license')})")
                continue
            if src.get("gated"):
                print(f"[SKIP gated by default] {ds_id} — accept terms on Hugging Face and pass explicitly if needed.")
                continue
            key = (ds_id, subset)
            if key in seen_sources:
                continue
            seen_sources.add(key)

            safe_name = f"{ds_id.replace('/', '__')}__{subset}".replace(".", "_") + ".jsonl"
            out_file = raw_out_dir / safe_name
            print(f"[STREAMING] {ds_id} (subset={subset}, max={max_per_source}) -> {out_file.name}")

            try:
                kwargs = {"split": "train", "streaming": True}
                if subset and subset != "default":
                    ds_stream = hf_load_dataset(ds_id, subset, **kwargs)
                else:
                    ds_stream = hf_load_dataset(ds_id, **kwargs)
            except Exception as exc:
                print(f"  [WARN] Could not stream {ds_id} ({subset}): {exc}")
                continue

            count = 0
            with open(out_file, "w", encoding="utf-8") as fh:
                for row in ds_stream:
                    normalized = _extract_hf_row(
                        row,
                        category=cat_name,
                        source=ds_id,
                        license_name=src.get("license", "Unspecified"),
                        commercial_ok=commercial_ok,
                    )
                    if normalized is None:
                        continue
                    fh.write(json.dumps(normalized, ensure_ascii=False) + "\n")
                    count += 1
                    if count >= max_per_source:
                        break
            print(f"  Saved {count} records.")
            if count > 0:
                written_files.append(out_file)

    return written_files


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream & process licensed public datasets for Jenus AI")
    parser.add_argument("--stage", default="stage_1_english_chat", help="Registry stage or 'all'")
    parser.add_argument("--max-per-source", type=int, default=2000)
    parser.add_argument("--version", default="v1_english_chat")
    parser.add_argument("--allow-non-commercial", action="store_true")
    parser.add_argument("--train-tokenizer", action="store_true")
    parser.add_argument("--vocab-size", type=int, default=32768)
    args = parser.parse_args()

    datasets_root = PROJECT_ROOT / "datasets"
    raw_dir = datasets_root / "raw" / args.version
    written = stream_stage_datasets(
        registry_path=datasets_root / "registry.yaml",
        raw_out_dir=raw_dir,
        stage=args.stage,
        max_per_source=args.max_per_source,
        allow_non_commercial=args.allow_non_commercial,
    )
    if not written:
        print("No datasets were streamed. Check network / stage filters.")
        return

    pipeline = DatasetPipeline(
        PipelineConfig(
            version=args.version,
            allow_non_commercial=args.allow_non_commercial,
            allowed_languages=["en"] if args.stage == "stage_1_english_chat" else None,
        )
    )
    metrics = pipeline.process_files(written, output_root=datasets_root)
    print(f"Processed {metrics['total_records']} clean records ({metrics['splits']}).")

    if args.train_tokenizer:
        tok_path = PROJECT_ROOT / "models" / "tokenizer" / "jenus_bpe.json"
        train_jsonl = datasets_root / "training" / args.version / "training.jsonl"
        train_byte_level_bpe([train_jsonl], tok_path, vocab_size=args.vocab_size)
        wrapper = JenusBPEWrapper(tok_path)
        # Re-run metrics token count using the newly trained tokenizer
        metrics = pipeline.process_files(
            written,
            output_root=datasets_root,
            token_counter=wrapper.count_tokens,
        )
        print(f"Updated dashboard with exact BPE token count: {metrics['total_tokens']:,}")


if __name__ == "__main__":
    main()
