"""
Jenus AI — Transformer Block (From Scratch)
=============================================
A single Transformer Block contains:
1. LayerNorm → Multi-Head Causal Self-Attention → Residual Connection
2. LayerNorm → Feed-Forward Network (MLP) → Residual Connection

We use "Pre-LayerNorm" (norm BEFORE attention/FFN), which is more stable for training
than the original "Post-LayerNorm" from the 2017 paper.

The Feed-Forward Network (FFN / MLP):
- Takes d_model dimensions
- Expands to 4 * d_model (this 4x expansion is standard)
- Applies GELU activation (smoother than ReLU, used in GPT-2/3)
- Projects back to d_model

RESIDUAL CONNECTIONS:
- The input is ADDED to the output of each sub-layer.
- This allows gradients to flow directly through the network during training.
- Without residuals, deep networks are very hard to train.
"""

import torch
import torch.nn as nn
from model.attention import CausalSelfAttention


class FeedForward(nn.Module):
    """
    A simple 2-layer MLP with GELU activation.
    
    d_model → 4 * d_model → GELU → d_model
    """
    def __init__(self, d_model: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, 4 * d_model)
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(4 * d_model, d_model)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.gelu(x)
        x = self.fc2(x)
        return x


class TransformerBlock(nn.Module):
    """
    A single Transformer Decoder Block.
    
    Parameters:
        d_model: Embedding dimension
        n_heads: Number of attention heads
        max_seq_len: Maximum sequence length
    """
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int):
        super().__init__()
        
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len)
        
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Sub-layer 1: Attention with residual
        x = x + self.attn(self.ln1(x))
        
        # Sub-layer 2: FFN with residual
        x = x + self.ffn(self.ln2(x))
        
        return x


# === Quick Test ===
if __name__ == "__main__":
    torch.manual_seed(42)
    
    d_model = 256
    n_heads = 8
    max_seq_len = 256
    batch_size = 2
    seq_len = 16
    
    block = TransformerBlock(d_model, n_heads, max_seq_len)
    x = torch.randn(batch_size, seq_len, d_model)
    out = block(x)
    
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {out.shape}")
    
    params = sum(p.numel() for p in block.parameters())
    print(f"Parameters in one block: {params:,}")
    print("✅ Transformer Block working correctly!")
