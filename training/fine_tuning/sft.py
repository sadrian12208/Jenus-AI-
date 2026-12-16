"""
Jenus AI - Supervised Fine-Tuning (Phase 5B: Chat, Personality & Style)
Fine-tunes our own pretrained Jenus model on curated human-written Q&A and
Jenus identity/style dialogues, using assistant-only loss masking (-100 on prompt tokens).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from data_pipeline.tokenizer_trainer import JenusBPEWrapper  # noqa: E402
from models.jenus_model import JenusForCausalLM  # noqa: E402
from training.checkpoint_manager import (  # noqa: E402
    append_metric_log,
    load_training_checkpoint,
    save_training_checkpoint,
)
from training.pretraining.pretrain import get_cosine_lr, resolve_precision  # noqa: E402


@dataclass
class SFTArgs:
    base_checkpoint_dir: str
    tokenizer_path: str
    train_jsonl: str
    val_jsonl: str | None = None
    output_dir: str = "models/checkpoints/sft"
    export_dir: str = "models/fine_tuned/jenus_sft"
    resume_from: str | None = None
    seq_len: int = 1024
    batch_size: int = 2
    grad_accum_steps: int = 8
    max_steps: int = 300
    learning_rate: float = 5e-5
    min_lr: float = 5e-6
    weight_decay: float = 0.05
    warmup_steps: int = 20
    grad_clip: float = 1.0
    eval_every: int = 50
    save_every: int = 100
    log_every: int = 10
    precision: str = "auto"


class SFTDataset(Dataset):
    """
    Formats chat/instruction JSONL into (input_ids, labels) with -100 masking on prompt tokens
    so SFT updates weights only on `<|assistant|>` response tokens.
    """

    def __init__(self, jsonl_path: str | Path, tokenizer: JenusBPEWrapper, seq_len: int) -> None:
        self.seq_len = seq_len
        self.pad_id = tokenizer.pad_id if tokenizer.pad_id is not None else 0
        self.samples: list[tuple[torch.Tensor, torch.Tensor]] = []

        with open(jsonl_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                prompt_text, target_text = self._split_prompt_target(obj)
                if not target_text:
                    continue

                prompt_ids = tokenizer.encode(prompt_text, add_eos=False) if prompt_text else []
                target_ids = tokenizer.encode(target_text, add_eos=True)

                full_ids = (prompt_ids + target_ids)[:seq_len]
                labels = ([-100] * len(prompt_ids) + target_ids)[:seq_len]

                if len(full_ids) < 2:
                    continue

                pad_len = seq_len - len(full_ids)
                if pad_len > 0:
                    full_ids = full_ids + [self.pad_id] * pad_len
                    labels = labels + [-100] * pad_len

                self.samples.append(
                    (
                        torch.tensor(full_ids, dtype=torch.long),
                        torch.tensor(labels, dtype=torch.long),
                    )
                )

        if not self.samples:
            raise ValueError(f"No valid SFT samples found in {jsonl_path}")

    @staticmethod
    def _split_prompt_target(obj: dict[str, Any]) -> tuple[str, str]:
        if "prompt" in obj and "response" in obj:
            return f"<|user|>\n{obj['prompt']}\n<|assistant|>\n", str(obj["response"])
        if "instruction" in obj and ("output" in obj or "response" in obj):
            resp = str(obj.get("output") or obj.get("response") or "")
            return f"<|user|>\n{obj['instruction']}\n<|assistant|>\n", resp
        text = str(obj.get("text", ""))
        marker = "<|assistant|>\n"
        if marker in text:
            idx = text.rfind(marker)
            return text[: idx + len(marker)], text[idx + len(marker) :].replace("<|endoftext|>", "").strip()
        return "", text

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.samples[idx]


@torch.no_grad()
def evaluate_sft_loss(
    model: JenusForCausalLM,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    max_batches: int = 20,
) -> float:
    model.eval()
    losses: list[float] = []
    for i, (ids, labels) in enumerate(val_loader):
        if i >= max_batches:
            break
        ids, labels = ids.to(device), labels.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda" and amp_dtype != torch.float32)):
            _, loss = model(ids, labels=labels)
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / max(1, len(losses))


def run_sft(args: SFTArgs) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, use_scaler = resolve_precision(args.precision, device)

    tokenizer = JenusBPEWrapper(args.tokenizer_path)
    model = JenusForCausalLM.load_checkpoint(args.base_checkpoint_dir, map_location=str(device)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_step = 0
    if args.resume_from:
        ckpt = load_training_checkpoint(args.resume_from, model, optimizer=optimizer, map_location=str(device))
        start_step = int(ckpt.get("step", 0))
        print(f"Resumed SFT from step {start_step}")

    train_ds = SFTDataset(args.train_jsonl, tokenizer, seq_len=args.seq_len)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    val_loader = None
    if args.val_jsonl and Path(args.val_jsonl).exists():
        val_ds = SFTDataset(args.val_jsonl, tokenizer, seq_len=args.seq_len)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

    log_file = Path(args.output_dir) / "sft_metrics.jsonl"
    data_iter = iter(train_loader)
    model.train()

    last_train_loss = 0.0
    last_val_loss: float | None = None
    t0 = time.time()

    for step in range(start_step + 1, args.max_steps + 1):
        lr = get_cosine_lr(step - 1, args.max_steps, args.warmup_steps, args.learning_rate, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for _ in range(args.grad_accum_steps):
            try:
                ids, labels = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                ids, labels = next(data_iter)

            ids, labels = ids.to(device), labels.to(device)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=(device.type == "cuda" and amp_dtype != torch.float32),
            ):
                _, loss = model(ids, labels=labels)
                scaled_loss = loss / args.grad_accum_steps

            scaler.scale(scaled_loss).backward()
            accum_loss += float(loss.item()) / args.grad_accum_steps

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        last_train_loss = accum_loss

        if step % args.log_every == 0 or step == args.max_steps:
            vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3) if device.type == "cuda" else 0.0
            print(f"[SFT] step={step}/{args.max_steps} | loss={last_train_loss:.4f} | lr={lr:.2e} | vram={vram_gb}GB")
            append_metric_log(log_file, {"phase": "sft", "step": step, "train_loss": last_train_loss, "lr": lr, "vram_gb": vram_gb})

        if val_loader is not None and (step % args.eval_every == 0 or step == args.max_steps):
            last_val_loss = evaluate_sft_loss(model, val_loader, device, amp_dtype)
            print(f"[SFT Eval] step={step} | val_loss={last_val_loss:.4f}")
            append_metric_log(log_file, {"phase": "sft_eval", "step": step, "val_loss": last_val_loss})

        if step % args.save_every == 0 or step == args.max_steps:
            save_training_checkpoint(
                args.output_dir,
                model=model,
                optimizer=optimizer,
                scheduler=None,
                step=step,
                train_loss=last_train_loss,
                val_loss=last_val_loss,
            )

    model.save_checkpoint(args.export_dir, extra_state={"final_step": args.max_steps, "sft_loss": last_train_loss})
    elapsed = round(time.time() - t0, 2)
    return {
        "final_step": args.max_steps,
        "sft_loss": round(last_train_loss, 4),
        "val_loss": round(last_val_loss, 4) if last_val_loss is not None else None,
        "elapsed_sec": elapsed,
        "export_dir": str(args.export_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Jenus AI Supervised Fine-Tuning")
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--tokenizer", default="models/tokenizer/jenus_bpe.json")
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--val-jsonl", default=None)
    parser.add_argument("--output-dir", default="models/checkpoints/sft")
    parser.add_argument("--export-dir", default="models/fine_tuned/jenus_sft")
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=5e-5)
    args = parser.parse_args()

    summary = run_sft(
        SFTArgs(
            base_checkpoint_dir=args.base_checkpoint,
            tokenizer_path=args.tokenizer,
            train_jsonl=args.train_jsonl,
            val_jsonl=args.val_jsonl,
            output_dir=args.output_dir,
            export_dir=args.export_dir,
            resume_from=args.resume_from,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum,
            max_steps=args.max_steps,
            learning_rate=args.lr,
        )
    )
    print("SFT complete:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
