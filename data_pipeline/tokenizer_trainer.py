"""
Jenus AI - Custom Byte-Level BPE Tokenizer Trainer & Wrapper (Phase 4)
Trains a UTF-8 byte-level BPE tokenizer from clean processed JSONL files.
Supports English-first training while remaining lossless across Bengali, Arabic, Hindi,
code, and every Unicode script (zero <unk> token drops on UTF-8 bytes).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers


DEFAULT_SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|pad|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
]


def iter_jsonl_texts(jsonl_paths: list[str | Path], batch_size: int = 1000) -> Iterable[list[str]]:
    """Stream text fields from processed JSONL files in memory-safe batches."""
    batch: list[str] = []
    for path in jsonl_paths:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                txt = obj.get("text", "")
                if txt:
                    batch.append(txt)
                if len(batch) >= batch_size:
                    yield batch
                    batch = []
    if batch:
        yield batch


def train_byte_level_bpe(
    jsonl_paths: list[str | Path],
    output_path: str | Path,
    vocab_size: int = 32768,
    min_frequency: int = 2,
    special_tokens: list[str] | None = None,
) -> Path:
    """Train a Byte-Level BPE tokenizer and save it to output_path."""
    tokens = special_tokens or list(DEFAULT_SPECIAL_TOKENS)
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=tokens,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    tokenizer.train_from_iterator(iter_jsonl_texts(jsonl_paths), trainer=trainer)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out_file))
    return out_file


class JenusBPEWrapper:
    """Convenience encode/decode & chat formatting wrapper around saved BPE tokenizer."""

    def __init__(self, tokenizer_path: str | Path) -> None:
        self.path = Path(tokenizer_path)
        self.tokenizer = Tokenizer.from_file(str(self.path))
        self.eos_id = self.tokenizer.token_to_id("<|endoftext|>")
        self.pad_id = self.tokenizer.token_to_id("<|pad|>")

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    def encode(self, text: str, add_eos: bool = False) -> list[int]:
        ids = self.tokenizer.encode(text).ids
        if add_eos and self.eos_id is not None:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text).ids)

    @staticmethod
    def format_chat(messages: list[dict[str, str]], add_generation_prompt: bool = True) -> str:
        chunks = []
        for msg in messages:
            role = msg.get("role", "user").strip().lower()
            content = msg.get("content", "").strip()
            chunks.append(f"<|{role}|>\n{content}")
        if add_generation_prompt:
            chunks.append("<|assistant|>\n")
        return "\n".join(chunks)
