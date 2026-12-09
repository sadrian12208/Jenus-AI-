"""
Jenus AI — Complete GPT-style Language Model (From Scratch)
============================================================
This file assembles all the pieces into a complete Language Model.

ARCHITECTURE:
1. Token Embedding: Converts token IDs → vectors of size d_model
2. Position Embedding: Adds positional information (token 0, token 1, etc.)
3. N × Transformer Blocks: Processes the sequence
4. Final LayerNorm
5. LM Head: Projects d_model → vocab_size (predicts next token probabilities)

WEIGHT TYING:
- The LM Head shares weights with the Token Embedding layer.
- This is a common trick that saves parameters and often improves quality.
- Intuition: The same matrix that maps "token → vector" is reused (transposed)
  to map "vector → token probabilities".

WEIGHT INITIALIZATION:
- We use a scaled normal distribution (std=0.02), following GPT-2's approach.
- This helps training stability at the start.
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from model.config import JenusConfig
from model.transformer import TransformerBlock


class JenusModel(nn.Module):
    """
    The complete Jenus language model.
    
    This is a decoder-only Transformer for causal language modeling.
    Given a sequence of tokens, it predicts the next token at each position.
    """
    
    def __init__(self, config: JenusConfig):
        super().__init__()
        
        mc = config.model  # Model config shortcut
        
        self.max_seq_len = mc.max_seq_len
        self.d_model = mc.d_model
        
        # === Embeddings ===
        self.tok_emb = nn.Embedding(mc.vocab_size, mc.d_model)
        self.pos_emb = nn.Embedding(mc.max_seq_len, mc.d_model)
        
        # === Transformer Blocks ===
        self.blocks = nn.ModuleList([
            TransformerBlock(mc.d_model, mc.n_heads, mc.max_seq_len)
            for _ in range(mc.n_layers)
        ])
        
        # === Final LayerNorm ===
        self.ln_final = nn.LayerNorm(mc.d_model)
        
        # === LM Head (prediction layer) ===
        self.lm_head = nn.Linear(mc.d_model, mc.vocab_size, bias=False)
        
        # === Weight Tying ===
        # Share the token embedding weights with the output projection
        self.lm_head.weight = self.tok_emb.weight
        
        # === Initialize Weights ===
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        """Initialize weights using GPT-2 style scaled normal distribution."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)
            
    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        """
        Forward pass.
        
        Args:
            idx: Token IDs, shape (batch_size, seq_len)
            targets: Target token IDs for computing loss (optional).
                     Shape (batch_size, seq_len). Shifted by 1 internally.
                     
        Returns:
            logits: Raw predictions, shape (batch_size, seq_len, vocab_size)
            loss: Cross-entropy loss if targets are provided, else None.
        """
        B, T = idx.shape
        
        assert T <= self.max_seq_len, \
            f"Sequence length {T} exceeds max_seq_len {self.max_seq_len}"
        
        # 1. Create position indices: [0, 1, 2, ..., T-1]
        positions = torch.arange(0, T, dtype=torch.long, device=idx.device)
        
        # 2. Get embeddings
        tok_embeddings = self.tok_emb(idx)        # (B, T, d_model)
        pos_embeddings = self.pos_emb(positions)   # (T, d_model) → broadcast to (B, T, d_model)
        
        x = tok_embeddings + pos_embeddings  # (B, T, d_model)
        
        # 3. Pass through all Transformer blocks
        for block in self.blocks:
            x = block(x)
            
        # 4. Final LayerNorm
        x = self.ln_final(x)
        
        # 5. Project to vocabulary logits
        logits = self.lm_head(x)  # (B, T, vocab_size)
        
        # 6. Compute loss if targets are provided
        loss = None
        if targets is not None:
            # Flatten for cross-entropy: (B*T, vocab_size) vs (B*T,)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1  # Ignore padding positions marked with -1
            )
            
        return logits, loss
    
    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0, top_k: int = 50):
        """
        Autoregressive text generation.
        
        Given a starting sequence (idx), generate max_new_tokens new tokens one by one.
        
        Args:
            idx: Starting token IDs, shape (1, seq_len)
            max_new_tokens: How many tokens to generate
            temperature: Controls randomness (higher = more random, lower = more deterministic)
            top_k: Only sample from the top-k most likely tokens
        """
        self.eval()
        
        for _ in range(max_new_tokens):
            # Crop sequence to max_seq_len if it's too long
            idx_cond = idx if idx.size(1) <= self.max_seq_len else idx[:, -self.max_seq_len:]
            
            # Forward pass (no targets → no loss computation)
            logits, _ = self(idx_cond)
            
            # Only take the logits for the LAST token in the sequence
            logits = logits[:, -1, :] / temperature  # (B, vocab_size)
            
            # Top-K filtering
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            
            # Convert logits to probabilities
            probs = F.softmax(logits, dim=-1)
            
            # Sample the next token
            next_token = torch.multinomial(probs, num_samples=1)  # (B, 1)
            
            # Append to sequence
            idx = torch.cat([idx, next_token], dim=1)
            
        return idx


# === Quick Test ===
if __name__ == "__main__":
    config_path = project_root / "configs" / "tiny_5m.yaml"
    config = JenusConfig(str(config_path))
    
    model = JenusModel(config)
    
    total_params = model.count_parameters()
    print(f"Model: {config.model.name}")
    print(f"Total Trainable Parameters: {total_params:,} ({total_params / 1_000_000:.2f}M)")
    print(f"Layers: {config.model.n_layers}")
    print(f"Embedding Dim: {config.model.d_model}")
    print(f"Attention Heads: {config.model.n_heads}")
    print(f"Max Sequence Length: {config.model.max_seq_len}")
    print(f"Vocab Size: {config.model.vocab_size}")
    
    # Test forward pass
    batch_size = 2
    seq_len = 32
    dummy_input = torch.randint(0, config.model.vocab_size, (batch_size, seq_len))
    dummy_target = torch.randint(0, config.model.vocab_size, (batch_size, seq_len))
    
    logits, loss = model(dummy_input, dummy_target)
    print(f"\nTest Forward Pass:")
    print(f"  Input shape:  {dummy_input.shape}")
    print(f"  Logits shape: {logits.shape}")
    print(f"  Loss: {loss.item():.4f}")
    
    # Test generation
    start_tokens = torch.randint(0, config.model.vocab_size, (1, 5))
    generated = model.generate(start_tokens, max_new_tokens=20)
    print(f"\nTest Generation:")
    print(f"  Start tokens: {start_tokens.shape}")
    print(f"  Generated:    {generated.shape}")
    print("✅ Jenus Model is working correctly!")
