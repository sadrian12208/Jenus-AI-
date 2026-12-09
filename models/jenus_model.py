"""
Jenus AI - Custom From-Scratch Decoder-Only Transformer (Phase 3)
Modern architecture combining RMSNorm, RoPE, SwiGLU, Grouped-Query Attention (GQA),
tied input/output embeddings, PyTorch SDPA, and gradient checkpointing.

Informed by Phase 1 study of OLMo, LitGPT, nanoGPT, and Transformers,
with zero external pretrained weights required.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml


@dataclass
class JenusConfig:
    """Configuration for a Jenus from-scratch causal language model."""

    name: str = "jenus-v0-125m"
    vocab_size: int = 32768
    d_model: int = 768
    n_layers: int = 16
    n_heads: int = 12
    n_kv_heads: int = 4
    intermediate_size: int = 2048
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    dropout: float = 0.0
    tie_word_embeddings: bool = True
    gradient_checkpointing: bool = False

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @classmethod
    def from_yaml(cls, path: str | Path) -> "JenusConfig":
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        model_dict = raw.get("model", raw)
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in model_dict.items() if k in valid_fields}
        return cls(**filtered)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def from_json(cls, path: str | Path) -> "JenusConfig":
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        valid_fields = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in valid_fields})


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (no bias, faster & more stable than LayerNorm)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(dtype)


def precompute_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine rotary embedding tables."""
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to query and key tensors."""
    # q, k: (batch, heads, seq_len, head_dim)
    seq_len = q.shape[-2]
    cos_slice = cos[:seq_len].unsqueeze(0).unsqueeze(0).to(dtype=q.dtype)
    sin_slice = sin[:seq_len].unsqueeze(0).unsqueeze(0).to(dtype=q.dtype)
    q_rot = (q * cos_slice) + (_rotate_half(q) * sin_slice)
    k_rot = (k * cos_slice) + (_rotate_half(k) * sin_slice)
    return q_rot, k_rot


class GroupedQueryAttention(nn.Module):
    """Multi-head / Grouped-Query causal self-attention using PyTorch SDPA."""

    def __init__(self, config: JenusConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.dropout = config.dropout

        self.q_proj = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.o_proj(attn_out)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network used in modern open transformers (OLMo-2, Llama, Qwen)."""

    def __init__(self, config: JenusConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.d_model, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.d_model, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class JenusBlock(nn.Module):
    """Pre-norm residual Transformer block with RMSNorm + GQA + SwiGLU."""

    def __init__(self, config: JenusConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = GroupedQueryAttention(config)
        self.mlp_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.mlp = SwiGLU(config)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class JenusForCausalLM(nn.Module):
    """Complete Jenus decoder-only language model trained from scratch."""

    def __init__(self, config: JenusConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.drop = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([JenusBlock(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope_cache(config.max_seq_len, config.head_dim, config.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Scale residual projection weights by 1/sqrt(2 * n_layers) for deep stability
        residual_std = 0.02 / math.sqrt(2 * config.n_layers)
        for name, param in self.named_parameters():
            if name.endswith(("o_proj.weight", "down_proj.weight")) and param.device.type != "meta":
                nn.init.normal_(param, mean=0.0, std=residual_std)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear) and module.weight.device.type != "meta":
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding) and module.weight.device.type != "meta":
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self, unique_only: bool = True) -> int:
        if unique_only:
            seen = set()
            total = 0
            for p in self.parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    total += p.numel()
            return total
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, seq_len = input_ids.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds model max_seq_len {self.config.max_seq_len}"
            )

        x = self.drop(self.tok_emb(input_ids))
        cos = self.rope_cos
        sin = self.rope_sin

        for layer in self.layers:
            if self.config.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(layer, x, cos, sin, use_reentrant=False)
            else:
                x = layer(x, cos, sin)

        x = self.norm(x)

        if labels is not None:
            logits = self.lm_head(x)
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            return logits, loss

        logits = self.lm_head(x[:, [-1], :])
        return logits, None

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_k: int = 50,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        was_training = self.training
        self.eval()
        idx = input_ids
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.max_seq_len :]
            logits, _ = self(idx_cond)
            next_logits = logits[:, -1, :]

            if temperature <= 0:
                next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                scaled = next_logits / temperature
                if top_k > 0:
                    vals, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
                    scaled = scaled.masked_fill(scaled < vals[:, [-1]], float("-inf"))
                probs = F.softmax(scaled, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)

            idx = torch.cat((idx, next_id), dim=1)
            if eos_token_id is not None and (next_id == eos_token_id).all():
                break

        if was_training:
            self.train()
        return idx

    def save_checkpoint(self, out_dir: str | Path, extra_state: dict[str, Any] | None = None) -> Path:
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        self.config.save_json(target / "config.json")
        payload = {"model_state_dict": self.state_dict()}
        if extra_state:
            payload.update(extra_state)
        ckpt_file = target / "model.pt"
        torch.save(payload, ckpt_file)
        return ckpt_file

    @classmethod
    def load_checkpoint(cls, checkpoint_dir: str | Path, map_location: str = "cpu") -> "JenusForCausalLM":
        target = Path(checkpoint_dir)
        config = JenusConfig.from_json(target / "config.json")
        model = cls(config)
        ckpt = torch.load(target / "model.pt", map_location=map_location, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        return model


def estimate_memory_gb(
    config: JenusConfig,
    batch_size: int = 4,
    seq_len: int = 1024,
    precision: str = "fp16",
    gradient_checkpointing: bool = True,
) -> dict[str, float]:
    """Estimate static weight size and approximate Colab training VRAM."""
    with torch.device("meta"):
        model = JenusForCausalLM(config)
        n_params = model.num_parameters(unique_only=True)

    bytes_per_weight = 2 if precision in ("fp16", "bf16") else 4
    weights_gb = (n_params * bytes_per_weight) / (1024 ** 3)
    # Mixed precision AdamW: fp32 master weights (4B) + fp32 grads/fp16 grads (~4B) + 2 Adam moments (8B)
    optimizer_and_grads_gb = (n_params * 16) / (1024 ** 3)
    # Approximate activation footprint (significantly reduced when gradient checkpointing is active)
    act_factor = 4 if gradient_checkpointing else 20
    activations_gb = (
        batch_size * seq_len * config.d_model * config.n_layers * act_factor * bytes_per_weight
    ) / (1024 ** 3)
    total_train_gb = weights_gb + optimizer_and_grads_gb + activations_gb

    return {
        "parameters_millions": round(n_params / 1e6, 2),
        "weights_gb": round(weights_gb, 3),
        "optimizer_and_grads_gb": round(optimizer_and_grads_gb, 3),
        "activations_est_gb": round(activations_gb, 3),
        "total_training_vram_est_gb": round(total_train_gb, 3),
    }
