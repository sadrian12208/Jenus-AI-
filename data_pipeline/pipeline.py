"""
Jenus AI - Dataset Collection, Cleaning, Deduplication, Splitting, Attribution & Dashboard (Phase 4)
Supports JSONL, CSV, and TXT inputs; strict license policy checking; script-based language
detection; exact deduplication; zero-leakage train/validation/test splits; versioning; and
interactive HTML/Markdown/JSON dashboard generation.
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
import random
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import yaml


CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
WHITESPACE_RE = re.compile(r"[ \t]+")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

ENGLISH_STOPWORDS = frozenset({
    "the", "and", "is", "in", "to", "of", "a", "for", "that", "with", "on", "as", "are", "this", "be",
})


@dataclass
class PipelineConfig:
    """Configuration for processing raw datasets into versioned train/val/test splits."""

    min_chars: int = 20
    max_chars: int = 32000
    min_words: int = 4
    max_line_repetition_ratio: float = 0.6
    train_ratio: float = 0.85
    val_ratio: float = 0.08
    test_ratio: float = 0.07
    seed: int = 42
    allow_non_commercial: bool = False
    allowed_languages: list[str] | None = None
    version: str = "v1"

    def __post_init__(self) -> None:
        total = round(self.train_ratio + self.val_ratio + self.test_ratio, 6)
        if abs(total - 1.0) > 1e-4:
            raise ValueError(f"Split ratios must sum to 1.0, got {total}")


@dataclass
class DatasetRecord:
    """Standardized record schema across pretraining and instruction formats."""

    text: str
    category: str = "General Knowledge"
    source: str = "local_custom"
    license: str = "Apache-2.0"
    commercial_allowed: bool = True
    record_type: str = "pretrain"  # 'pretrain' or 'chat'
    language: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)


def clean_text(raw: str) -> str:
    """Normalize unicode, strip control chars, and collapse redundant whitespace."""
    if not isinstance(raw, str):
        return ""
    text = unicodedata.normalize("NFC", raw)
    text = html.unescape(text)
    text = CONTROL_CHARS_RE.sub("", text)
    lines = [WHITESPACE_RE.sub(" ", line).strip() for line in text.splitlines()]
    cleaned = "\n".join(lines).strip()
    cleaned = MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned


def detect_language(text: str) -> str:
    """Lightweight dependency-free script and stopword language detector."""
    if not text or not text.strip():
        return "unknown"

    counts: Counter[str] = Counter()
    alpha_total = 0
    for ch in text:
        code = ord(ch)
        if 0x0980 <= code <= 0x09FF:
            counts["bn"] += 1
            alpha_total += 1
        elif 0x0600 <= code <= 0x06FF:
            counts["ar"] += 1
            alpha_total += 1
        elif 0x0900 <= code <= 0x097F:
            counts["hi"] += 1
            alpha_total += 1
        elif 0x4E00 <= code <= 0x9FFF:
            counts["zh"] += 1
            alpha_total += 1
        elif 0x3040 <= code <= 0x30FF:
            counts["ja"] += 1
            alpha_total += 1
        elif 0xAC00 <= code <= 0xD7AF:
            counts["ko"] += 1
            alpha_total += 1
        elif 0x0400 <= code <= 0x04FF:
            counts["ru"] += 1
            alpha_total += 1
        elif ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
            counts["latin"] += 1
            alpha_total += 1

    if alpha_total == 0:
        return "unknown"

    top_script, top_count = counts.most_common(1)[0]
    if top_script != "latin":
        return top_script if (top_count / alpha_total) >= 0.2 else "mixed"

    words = set(re.findall(r"[a-z]+", text.lower()))
    if words & ENGLISH_STOPWORDS or len(words) >= 2:
        return "en"
    return "latin"


def format_record_text(raw_row: dict[str, Any]) -> tuple[str, str]:
    """Extract normalized text and record type ('pretrain' or 'chat') from flexible row keys."""
    if "messages" in raw_row and isinstance(raw_row["messages"], list):
        parts = []
        for msg in raw_row["messages"]:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "user")).strip().lower()
            content = clean_text(str(msg.get("content", "")))
            if content:
                parts.append(f"<|{role}|>\n{content}")
        if parts:
            return "\n".join(parts) + "\n<|endoftext|>", "chat"
        return "", "chat"

    if "instruction" in raw_row or "prompt" in raw_row:
        prompt = clean_text(str(raw_row.get("instruction") or raw_row.get("prompt") or ""))
        inp = clean_text(str(raw_row.get("input") or ""))
        resp = clean_text(str(raw_row.get("output") or raw_row.get("response") or ""))
        if prompt and resp:
            user_block = f"{prompt}\n{inp}".strip() if inp else prompt
            formatted = f"<|user|>\n{user_block}\n<|assistant|>\n{resp}\n<|endoftext|>"
            return formatted, "chat"
        return "", "chat"

    text = clean_text(str(raw_row.get("text") or ""))
    return text, str(raw_row.get("record_type") or "pretrain")


def _line_repetition_ratio(text: str) -> float:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) <= 2:
        return 0.0
    unique_lines = len(set(lines))
    return 1.0 - (unique_lines / len(lines))


def _canonical_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def load_raw_file(path: str | Path, defaults: dict[str, Any] | None = None) -> tuple[list[dict[str, Any]], int]:
    """Load records from .jsonl, .csv, or .txt and count malformed rows."""
    file_path = Path(path)
    defaults = defaults or {}
    ext = file_path.suffix.lower()
    rows: list[dict[str, Any]] = []
    malformed = 0

    if ext == ".jsonl":
        with open(file_path, "r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                    if not isinstance(obj, dict):
                        malformed += 1
                        continue
                    merged = {**defaults, **obj}
                    rows.append(merged)
                except json.JSONDecodeError:
                    malformed += 1
    elif ext == ".csv":
        with open(file_path, "r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if not row:
                    malformed += 1
                    continue
                merged = {**defaults, **row}
                if "commercial_allowed" in merged and isinstance(merged["commercial_allowed"], str):
                    merged["commercial_allowed"] = merged["commercial_allowed"].strip().lower() in ("true", "1", "yes")
                rows.append(merged)
    elif ext == ".txt":
        with open(file_path, "r", encoding="utf-8") as fh:
            content = fh.read()
        blocks = content.split("<|endoftext|>") if "<|endoftext|>" in content else content.split("\n\n")
        for block in blocks:
            if block.strip():
                rows.append({**defaults, "text": block})
    else:
        raise ValueError(f"Unsupported dataset extension '{ext}'. Supported: .jsonl, .csv, .txt")

    return rows, malformed


def load_registry(registry_path: str | Path) -> dict[str, Any]:
    with open(registry_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


class DatasetPipeline:
    """End-to-end dataset validation, cleaning, dedup, splitting, and dashboard generator."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()

    def process_files(
        self,
        input_paths: list[str | Path],
        output_root: str | Path,
        token_counter: Callable[[str], int] | None = None,
        defaults: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        out_root = Path(output_root)
        version = self.config.version

        raw_rows: list[dict[str, Any]] = []
        malformed_count = 0
        for p in input_paths:
            rows, bad = load_raw_file(p, defaults=defaults)
            raw_rows.extend(rows)
            malformed_count += bad

        total_input_records = len(raw_rows) + malformed_count
        invalid_records = malformed_count
        license_filtered = 0
        quality_filtered = 0
        language_filtered = 0
        duplicate_count = 0

        seen_hashes: set[str] = set()
        clean_records: list[DatasetRecord] = []

        for row in raw_rows:
            commercial_ok = bool(row.get("commercial_allowed", True))
            if not self.config.allow_non_commercial and not commercial_ok:
                license_filtered += 1
                continue

            text, rec_type = format_record_text(row)
            if not text:
                invalid_records += 1
                continue

            if len(text) < self.config.min_chars or len(text) > self.config.max_chars:
                quality_filtered += 1
                continue

            if len(text.split()) < self.config.min_words:
                quality_filtered += 1
                continue

            if _line_repetition_ratio(text) > self.config.max_line_repetition_ratio:
                quality_filtered += 1
                continue

            lang = clean_text(str(row.get("language") or "")) or detect_language(text)
            if lang == "unknown":
                lang = detect_language(text)

            if self.config.allowed_languages and lang not in self.config.allowed_languages:
                language_filtered += 1
                continue

            digest = _canonical_hash(text)
            if digest in seen_hashes:
                duplicate_count += 1
                continue
            seen_hashes.add(digest)

            clean_records.append(
                DatasetRecord(
                    text=text,
                    category=str(row.get("category") or "General Knowledge"),
                    source=str(row.get("source") or "local_custom"),
                    license=str(row.get("license") or "Unspecified"),
                    commercial_allowed=commercial_ok,
                    record_type=rec_type,
                    language=lang,
                )
            )

        # Deterministic shuffle AFTER deduplication guarantees zero leakage across splits
        rng = random.Random(self.config.seed)
        shuffled = list(clean_records)
        rng.shuffle(shuffled)

        n = len(shuffled)
        n_train = int(n * self.config.train_ratio)
        n_val = int(n * self.config.val_ratio)
        if n >= 3:
            if self.config.val_ratio > 0 and n_val == 0:
                n_val = 1
            if self.config.test_ratio > 0 and (n - n_train - n_val) == 0 and n_train > 1:
                n_train -= 1
            if n_train == 0:
                n_train = max(1, n - n_val - 1)
        elif n > 0 and n_train == 0:
            n_train = n

        splits = {
            "training": shuffled[:n_train],
            "validation": shuffled[n_train : n_train + n_val],
            "testing": shuffled[n_train + n_val :],
        }

        processed_dir = out_root / "processed" / version
        processed_dir.mkdir(parents=True, exist_ok=True)
        self._write_jsonl(processed_dir / "all_clean.jsonl", shuffled)

        split_counts: dict[str, int] = {}
        for split_name, items in splits.items():
            split_dir = out_root / split_name / version
            split_dir.mkdir(parents=True, exist_ok=True)
            self._write_jsonl(split_dir / f"{split_name}.jsonl", items)
            split_counts[split_name] = len(items)

        metrics = self._build_metrics(
            version=version,
            total_input_records=total_input_records,
            invalid_records=invalid_records,
            duplicate_count=duplicate_count,
            license_filtered=license_filtered,
            quality_filtered=quality_filtered,
            language_filtered=language_filtered,
            clean_records=shuffled,
            split_counts=split_counts,
            token_counter=token_counter,
            input_paths=[str(Path(p)) for p in input_paths],
        )

        self._write_manifest_and_dashboard(out_root, processed_dir, metrics)
        return metrics

    def _write_jsonl(self, path: Path, records: list[DatasetRecord]) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")

    def _build_metrics(
        self,
        version: str,
        total_input_records: int,
        invalid_records: int,
        duplicate_count: int,
        license_filtered: int,
        quality_filtered: int,
        language_filtered: int,
        clean_records: list[DatasetRecord],
        split_counts: dict[str, int],
        token_counter: Callable[[str], int] | None,
        input_paths: list[str],
    ) -> dict[str, Any]:
        lang_dist = Counter(r.language for r in clean_records)
        cat_dist = Counter(r.category for r in clean_records)
        source_dist = Counter(r.source for r in clean_records)
        license_dist = Counter(r.license for r in clean_records)

        if token_counter is not None:
            total_tokens = sum(token_counter(r.text) for r in clean_records)
            token_method = "custom_bpe_tokenizer"
        else:
            # Approximate fallback (~1.3 tokens per whitespace word) before tokenizer is trained
            total_tokens = sum(max(1, int(len(r.text.split()) * 1.3)) for r in clean_records)
            token_method = "estimated_word_heuristic"

        dedup_denom = max(1, len(clean_records) + duplicate_count)
        dup_pct = round((duplicate_count / dedup_denom) * 100.0, 2)

        return {
            "version": version,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "config": asdict(self.config),
            "input_files": input_paths,
            "total_input_records": total_input_records,
            "total_records": len(clean_records),
            "total_tokens": total_tokens,
            "token_counting_method": token_method,
            "invalid_records": invalid_records,
            "duplicate_records_removed": duplicate_count,
            "duplicate_percentage": dup_pct,
            "license_filtered_records": license_filtered,
            "quality_filtered_records": quality_filtered,
            "language_filtered_records": language_filtered,
            "splits": split_counts,
            "language_distribution": dict(lang_dist.most_common()),
            "dataset_categories": dict(cat_dist.most_common()),
            "data_sources": dict(source_dist.most_common()),
            "licensing_status": dict(license_dist.most_common()),
        }

    def _write_manifest_and_dashboard(self, out_root: Path, processed_dir: Path, metrics: dict[str, Any]) -> None:
        manifest_path = processed_dir / "manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2, ensure_ascii=False)

        dash_dir = out_root / "dashboard"
        dash_dir.mkdir(parents=True, exist_ok=True)
        with open(dash_dir / f"metrics_{metrics['version']}.json", "w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2, ensure_ascii=False)

        md_lines = [
            f"# Jenus AI — Dataset Dashboard ({metrics['version']})",
            "",
            f"- **Generated (UTC):** {metrics['generated_at_utc']}",
            f"- **Total Clean Records:** {metrics['total_records']} (from {metrics['total_input_records']} input records)",
            f"- **Total Tokens:** {metrics['total_tokens']:,} (`{metrics['token_counting_method']}`)",
            f"- **Duplicate Percentage:** {metrics['duplicate_percentage']}% ({metrics['duplicate_records_removed']} removed)",
            f"- **Invalid Records:** {metrics['invalid_records']}",
            f"- **Filtered (License / Quality / Language):** {metrics['license_filtered_records']} / {metrics['quality_filtered_records']} / {metrics['language_filtered_records']}",
            f"- **Splits:** Train={metrics['splits']['training']} | Val={metrics['splits']['validation']} | Test={metrics['splits']['testing']}",
            "",
            "## Language Distribution",
            *[f"- `{k}`: {v}" for k, v in metrics["language_distribution"].items()],
            "",
            "## Dataset Categories",
            *[f"- `{k}`: {v}" for k, v in metrics["dataset_categories"].items()],
            "",
            "## Data Sources",
            *[f"- `{k}`: {v}" for k, v in metrics["data_sources"].items()],
            "",
            "## Licensing Status",
            *[f"- `{k}`: {v}" for k, v in metrics["licensing_status"].items()],
            "",
        ]
        with open(dash_dir / f"dashboard_{metrics['version']}.md", "w", encoding="utf-8") as fh:
            fh.write("\n".join(md_lines))

        html_doc = self._render_html_dashboard(metrics)
        with open(dash_dir / f"dashboard_{metrics['version']}.html", "w", encoding="utf-8") as fh:
            fh.write(html_doc)

    def _render_html_dashboard(self, m: dict[str, Any]) -> str:
        def rows_html(mapping: dict[str, int]) -> str:
            if not mapping:
                return "<tr><td colspan='2'>None</td></tr>"
            return "".join(
                f"<tr><td>{html.escape(str(k))}</td><td>{v}</td></tr>" for k, v in mapping.items()
            )

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Jenus AI Dataset Dashboard ({html.escape(m['version'])})</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 2rem; background: #0f172a; color: #e2e8f0; }}
  h1, h2 {{ color: #38bdf8; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 1rem; margin-bottom: 1.5rem; }}
  .card {{ background: #1e293b; padding: 1rem; border-radius: 10px; border: 1px solid #334155; }}
  .val {{ font-size: 1.5rem; font-weight: 700; color: #f8fafc; }}
  .lbl {{ font-size: 0.85rem; color: #94a3b8; }}
  .tables {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 1.25rem; }}
  table {{ width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 8px; overflow: hidden; }}
  th, td {{ padding: 0.6rem 0.8rem; border-bottom: 1px solid #334155; text-align: left; }}
  th {{ background: #0284c7; color: #fff; }}
</style>
</head>
<body>
  <h1>Jenus AI — Dataset Dashboard ({html.escape(m['version'])})</h1>
  <p>Generated: {html.escape(m['generated_at_utc'])} | Token Method: {html.escape(m['token_counting_method'])}</p>
  <div class="grid">
    <div class="card"><div class="lbl">Total Clean Records</div><div class="val">{m['total_records']}</div></div>
    <div class="card"><div class="lbl">Total Tokens</div><div class="val">{m['total_tokens']:,}</div></div>
    <div class="card"><div class="lbl">Duplicate %</div><div class="val">{m['duplicate_percentage']}%</div></div>
    <div class="card"><div class="lbl">Invalid Records</div><div class="val">{m['invalid_records']}</div></div>
    <div class="card"><div class="lbl">Train / Val / Test</div><div class="val">{m['splits']['training']} / {m['splits']['validation']} / {m['splits']['testing']}</div></div>
  </div>
  <div class="tables">
    <div><h2>Language Distribution</h2><table><tr><th>Language</th><th>Count</th></tr>{rows_html(m['language_distribution'])}</table></div>
    <div><h2>Dataset Categories</h2><table><tr><th>Category</th><th>Count</th></tr>{rows_html(m['dataset_categories'])}</table></div>
    <div><h2>Data Sources</h2><table><tr><th>Source</th><th>Count</th></tr>{rows_html(m['data_sources'])}</table></div>
    <div><h2>Licensing Status</h2><table><tr><th>License</th><th>Count</th></tr>{rows_html(m['licensing_status'])}</table></div>
  </div>
</body>
</html>
"""
