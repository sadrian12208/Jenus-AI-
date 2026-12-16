"""
Jenus AI - Custom Identity & Configuration Manager (Phase 6)
Keeps Jenus / Scryvian AI identity, personality, and generation settings
strictly separate from the underlying model weights.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class JenusIdentity:
    name: str = "Jenus"
    powered_by: str = "Scryvian AI"
    version: str = "0.1.0"
    system_instructions: str = (
        "You are Jenus, an independent AI assistant powered by Scryvian AI. "
        "Be clear, direct, and honest. Clearly distinguish your own learned "
        "knowledge from external retrieved documents."
    )
    tone: str = "direct, helpful, friendly"
    response_style: str = "concise and practical"
    temperature: float = 0.7
    top_k: int = 50
    max_new_tokens: int = 256
    max_context_length: int = 2048
    inference_mode: str = "auto"
    checkpoint_dir: str = "models/fine_tuned/jenus_sft"
    tokenizer_path: str = "models/tokenizer/jenus_bpe.json"
    colab_inference_url: str = ""

    @classmethod
    def from_yaml(cls, path: str | Path) -> "JenusIdentity":
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        data = raw.get("identity", raw)
        pers = data.get("personality", {})
        gen = data.get("generation", {})
        rt = data.get("runtime", {})
        return cls(
            name=data.get("name", "Jenus"),
            powered_by=data.get("powered_by", "Scryvian AI"),
            version=data.get("version", "0.1.0"),
            system_instructions=data.get("system_instructions", cls.system_instructions),
            tone=pers.get("tone", cls.tone),
            response_style=pers.get("response_style", cls.response_style),
            temperature=float(gen.get("temperature", 0.7)),
            top_k=int(gen.get("top_k", 50)),
            max_new_tokens=int(gen.get("max_new_tokens", 256)),
            max_context_length=int(gen.get("max_context_length", 2048)),
            inference_mode=rt.get("inference_mode", "auto"),
            checkpoint_dir=rt.get("checkpoint_dir", "models/fine_tuned/jenus_sft"),
            tokenizer_path=rt.get("tokenizer_path", "models/tokenizer/jenus_bpe.json"),
            colab_inference_url=rt.get("colab_inference_url", ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def build_prompt(
        self,
        user_message: str,
        history: list[dict[str, str]] | None = None,
        retrieved_docs: list[dict[str, str]] | None = None,
    ) -> str:
        """Assemble system identity, optional RAG context, and chat history."""
        parts = [f"<|system|>\n{self.system_instructions.strip()}"]
        if retrieved_docs:
            doc_lines = ["\n[Retrieved External Documents - cite these separately from learned memory]:"]
            for i, d in enumerate(retrieved_docs, 1):
                src = d.get("source", "document")
                txt = d.get("text", "").strip()
                doc_lines.append(f"[{i}] ({src}): {txt}")
            parts.append("\n".join(doc_lines))

        for msg in history or []:
            role = msg.get("role", "user").strip().lower()
            content = msg.get("content", "").strip()
            if content:
                parts.append(f"<|{role}|>\n{content}")

        parts.append(f"<|user|>\n{user_message.strip()}\n<|assistant|>\n")
        return "\n".join(parts)
