"""
Jenus AI — Multi-Head Causal Self-Attention (From Scratch)
==========================================================
This is the core attention mechanism of a Transformer.

HOW IT WORKS:
1. Input comes in as a sequence of vectors (e.g., "Hello world" → 2 vectors of size d_model).
2. We project them into Query (Q), Key (K), and Value (V) matrices.
3. We compute "attention scores" = how much each token should attend to every other token.
4. CAUSAL MASK: We prevent each token from looking at FUTURE tokens (this is what makes it "causal").
   Token 1 can only see token 1.
   Token 2 can see tokens 1, 2.
   Token 3 can see tokens 1, 2, 3.
   This is how the model learns to PREDICT the next token.
5. We multiply scores by Values to get the output.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """
    Multi-Head Causal Self-Attention.
    
    Parameters:
        d_model:  The dimensionality of embeddings (e.g., 256 for our 5M model).
        n_heads:  Number of parallel attention heads (e.g., 8).
        max_seq_len: Maximum sequence length for the causal mask (e.g., 256).
    """
    
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int):
        super().__init__()
        
        assert d_model % n_heads == 0, \
            f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads  # Each head gets a slice of the dimension
        
        # Q, K, V projections combined into one linear layer for efficiency.
        # Input: (batch, seq_len, d_model) → Output: (batch, seq_len, 3 * d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        
        # Output projection after attention
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        
        # Causal Mask: A lower-triangular matrix of 1s.
        # We register it as a "buffer" (not a trainable parameter).
        # Shape: (1, 1, max_seq_len, max_seq_len)
        causal_mask = torch.tril(torch.ones(max_seq_len, max_seq_len))
        self.register_buffer("causal_mask", causal_mask.view(1, 1, max_seq_len, max_seq_len))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: Tensor of shape (batch_size, seq_len, d_model)
        Returns: Tensor of the same shape.
        """
        B, T, C = x.shape  # Batch, Sequence Length, Channels (d_model)
        
        # 1. Project input to Q, K, V
        qkv = self.qkv_proj(x)  # (B, T, 3 * d_model)
        q, k, v = qkv.chunk(3, dim=-1)  # Each is (B, T, d_model)
        
        # 2. Reshape for multi-head attention
        # (B, T, d_model) → (B, T, n_heads, head_dim) → (B, n_heads, T, head_dim)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        
        # 3. Compute attention scores
        # (B, n_heads, T, head_dim) @ (B, n_heads, head_dim, T) → (B, n_heads, T, T)
        scale = math.sqrt(self.head_dim)
        attn_scores = (q @ k.transpose(-2, -1)) / scale
        
        # 4. Apply causal mask: set future positions to -infinity so softmax makes them 0
        attn_scores = attn_scores.masked_fill(
            self.causal_mask[:, :, :T, :T] == 0,
            float('-inf')
        )
        
        # 5. Softmax to get attention weights (probabilities)
        attn_weights = F.softmax(attn_scores, dim=-1)
        
        # 6. Multiply weights by values
        # (B, n_heads, T, T) @ (B, n_heads, T, head_dim) → (B, n_heads, T, head_dim)
        attn_output = attn_weights @ v
        
        # 7. Reshape back: (B, n_heads, T, head_dim) → (B, T, d_model)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, C)
        
        # 8. Final output projection
        output = self.out_proj(attn_output)
        
        return output


# === Quick Test ===
if __name__ == "__main__":
    torch.manual_seed(42)
    
    d_model = 256
    n_heads = 8
    max_seq_len = 256
    batch_size = 2
    seq_len = 16  # A short test sequence
    
    attn = CausalSelfAttention(d_model, n_heads, max_seq_len)
    x = torch.randn(batch_size, seq_len, d_model)
    out = attn(x)
    
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Attention parameters: {sum(p.numel() for p in attn.parameters()):,}")
    print("✅ Causal Self-Attention working correctly!")
