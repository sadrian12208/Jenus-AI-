"""
Jenus AI - Pretraining Pipeline (Phase 5A: From-Scratch & Continued Pretraining)
Supports:
- Training Jenus-v0-280M from zero (random initialization) on public raw text
- Continued pretraining from an existing Jenus checkpoint
- Mixed precision (fp16 on T4, bf16 on L4/A100, fp32 on CPU)
- Gradient accumulation, gradient checkpointing, cosine LR schedule, GPU VRAM logging
- Safe checkpointing & interrupted Colab session recovery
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

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from data_pipeline.tokenizer_trainer import JenusBPEWrapper  # noqa: E402
from models.jenus_model import JenusConfig, JenusForCausalLM  # noqa: E402
from training.checkpoint_manager import (  # noqa: E402
    append_metric_log,
    load_training_checkpoint,
    save_training_checkpoint,
)


@dataclass
class PretrainArgs:
    model_config_path: str
    tokenizer_path: str
    train_jsonl: str
    val_jsonl: str | None = None
    output_dir: str = "models/checkpoints/pretrain"
    export_dir: str = "models/base_models/jenus_pretrained"
    resume_from: str | None = None
    seq_len: int = 1024
    batch_size: int = 2
    grad_accum_steps: int = 16
    max_steps: int = 1000
    learning_rate: float = 4e-4
    min_lr: float = 4e-5
    weight_decay: float = 0.1
    warmup_steps: int = 50
    grad_clip: float = 1.0
    eval_every: int = 100
    save_every: int = 200
    log_every: int = 10
    precision: str = "auto"  # auto, fp16, bf16, fp32


class PackedTextDataset(Dataset):
    """Memory-mapped token dataset (nanoGPT style) using <200MB RAM even for 300M+ tokens."""

    def __init__(self, jsonl_path: str | Path, tokenizer: JenusBPEWrapper, seq_len: int) -> None:
        self.seq_len = seq_len
        src = Path(jsonl_path)
        bin_path = src.with_suffix(".tokens.bin")
        dtype = np.uint16 if tokenizer.vocab_size <= 65535 else np.int32

        if not bin_path.exists() or bin_path.stat().st_mtime < src.stat().st_mtime:
            print(f"[Data] Tokenizing {src.name} to disk cache ({bin_path.name})...", flush=True)
            tmp_path = bin_path.with_suffix(".tmp.bin")
            buf: list[int] = []
            total_tokens = 0
            lines_read = 0
            with open(src, "r", encoding="utf-8") as fh, open(tmp_path, "wb") as out_f:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    txt = obj.get("text", "")
                    if txt:
                        buf.extend(tokenizer.encode(txt, add_eos=True))
                    lines_read += 1
                    if len(buf) >= 250_000:
                        arr = np.asarray(buf, dtype=dtype)
                        arr.tofile(out_f)
                        total_tokens += len(buf)
                        buf.clear()
                    if lines_read % 50_000 == 0:
                        print(f"[Data]   tokenized {lines_read:,} records ({total_tokens + len(buf):,} tokens)...", flush=True)

                if total_tokens + len(buf) < seq_len + 1:
                    pad_id = tokenizer.pad_id if tokenizer.pad_id is not None else 0
                    buf.extend([pad_id] * (seq_len + 1 - (total_tokens + len(buf))))
                if buf:
                    np.asarray(buf, dtype=dtype).tofile(out_f)
                    total_tokens += len(buf)
                    buf.clear()

            tmp_path.replace(bin_path)
            print(f"[Data] Finished {src.name}: {lines_read:,} records -> {total_tokens:,} tokens.", flush=True)
        else:
            print(f"[Data] Using cached tokenized binary: {bin_path.name}", flush=True)

        self.data = np.memmap(bin_path, dtype=dtype, mode="r")
        self.num_blocks = max(1, (len(self.data) - 1) // seq_len)

    def __len__(self) -> int:
        return self.num_blocks

    def __getitem__(self, idx: int) -> torch.Tensor:
        start = idx * self.seq_len
        block = np.array(self.data[start : start + self.seq_len], dtype=np.int64)
        return torch.from_numpy(block)


def resolve_precision(precision: str, device: torch.device) -> tuple[torch.dtype, bool]:
    """Select safe mixed-precision dtype and GradScaler flag for the current hardware."""
    if device.type != "cuda":
        return torch.float32, False
    if precision == "auto":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16, False
        return torch.float16, True
    if precision == "bf16":
        return torch.bfloat16, False
    if precision == "fp16":
        return torch.float16, True
    return torch.float32, False


def get_cosine_lr(step: int, max_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def evaluate_loss(
    model: JenusForCausalLM,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    max_batches: int = 20,
) -> float:
    model.eval()
    losses: list[float] = []
    for i, batch in enumerate(val_loader):
        if i >= max_batches:
            break
        batch = batch.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda" and amp_dtype != torch.float32)):
            _, loss = model(batch, labels=batch)
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / max(1, len(losses))


def run_pretraining(args: PretrainArgs) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, use_scaler = resolve_precision(args.precision, device)

    config = JenusConfig.from_yaml(args.model_config_path)
    tokenizer = JenusBPEWrapper(args.tokenizer_path)
    if tokenizer.vocab_size != config.vocab_size:
        config.vocab_size = tokenizer.vocab_size

    model = JenusForCausalLM(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_step = 0
    if args.resume_from:
        ckpt = load_training_checkpoint(args.resume_from, model, optimizer=optimizer, map_location=str(device))
        start_step = int(ckpt.get("step", 0))
        print(f"Resumed pretraining from step {start_step} ({args.resume_from})")

    train_ds = PackedTextDataset(args.train_jsonl, tokenizer, seq_len=args.seq_len)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    val_loader = None
    if args.val_jsonl and Path(args.val_jsonl).exists():
        val_ds = PackedTextDataset(args.val_jsonl, tokenizer, seq_len=args.seq_len)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

    log_file = Path(args.output_dir) / "train_metrics.jsonl"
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
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)

            batch = batch.to(device)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=(device.type == "cuda" and amp_dtype != torch.float32),
            ):
                _, loss = model(batch, labels=batch)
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
            ppl = round(math.exp(min(20.0, last_train_loss)), 2)
            print(f"[Pretrain] step={step}/{args.max_steps} | loss={last_train_loss:.4f} | ppl={ppl} | lr={lr:.2e} | vram={vram_gb}GB")
            append_metric_log(log_file, {"phase": "pretrain", "step": step, "train_loss": last_train_loss, "ppl": ppl, "lr": lr, "vram_gb": vram_gb})

        if val_loader is not None and (step % args.eval_every == 0 or step == args.max_steps):
            last_val_loss = evaluate_loss(model, val_loader, device, amp_dtype)
            val_ppl = round(math.exp(min(20.0, last_val_loss)), 2)
            print(f"[Pretrain Eval] step={step} | val_loss={last_val_loss:.4f} | val_ppl={val_ppl}")
            append_metric_log(log_file, {"phase": "pretrain_eval", "step": step, "val_loss": last_val_loss, "val_ppl": val_ppl})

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

    model.save_checkpoint(args.export_dir, extra_state={"final_step": args.max_steps, "train_loss": last_train_loss})
    elapsed = round(time.time() - t0, 2)
    return {
        "final_step": args.max_steps,
        "train_loss": round(last_train_loss, 4),
        "val_loss": round(last_val_loss, 4) if last_val_loss is not None else None,
        "elapsed_sec": elapsed,
        "export_dir": str(args.export_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Jenus AI From-Scratch Pretraining")
    parser.add_argument("--config", default="models/configurations/jenus_280m.yaml")
    parser.add_argument("--tokenizer", default="models/tokenizer/jenus_bpe.json")
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--val-jsonl", default=None)
    parser.add_argument("--output-dir", default="models/checkpoints/pretrain")
    parser.add_argument("--export-dir", default="models/base_models/jenus_pretrained")
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=4e-4)
    args = parser.parse_args()

    summary = run_pretraining(
        PretrainArgs(
            model_config_path=args.config,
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
    print("Pretraining complete:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
