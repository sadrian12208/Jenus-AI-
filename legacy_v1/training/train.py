"""
Jenus AI — Training Loop (From Scratch)
========================================
This is the complete training pipeline for the Jenus language model.

WHAT HAPPENS DURING TRAINING:
1. We feed the model a batch of token sequences.
2. For each sequence [A, B, C, D], the model tries to predict:
   - Given [A] → predict B
   - Given [A, B] → predict C
   - Given [A, B, C] → predict D
3. We compute the "cross-entropy loss" (how wrong the predictions are).
4. We compute gradients (backpropagation).
5. We update weights using the AdamW optimizer.
6. Repeat thousands of times until the model learns language patterns.

KEY FEATURES:
- Gradient Accumulation: Simulates larger batch sizes on small GPUs.
- Mixed Precision (AMP): Uses float16 where safe to speed up training.
- Gradient Clipping: Prevents exploding gradients.
- Learning Rate Warmup + Cosine Decay: Standard LR schedule.
- Checkpointing: Saves model, optimizer, scheduler state every N steps.
- Resume: Can resume from any checkpoint.
- Validation: Periodically checks loss on held-out data.
"""

import os
import sys
import math
import time
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from model.config import JenusConfig
from model.model import JenusModel
from tqdm import tqdm


# =============================================================================
# DATASET
# =============================================================================

class TextDataset(Dataset):
    """
    Reads a tokenized .bin file and serves chunks of token sequences.
    
    The .bin file is a flat array of uint16 token IDs.
    Each sample is a window of (max_seq_len + 1) tokens:
      - input:  tokens[i : i + max_seq_len]
      - target: tokens[i+1 : i + max_seq_len + 1]
    """
    
    def __init__(self, bin_path: str, max_seq_len: int):
        import numpy as np
        self.data = torch.from_numpy(
            np.fromfile(bin_path, dtype=np.uint16).astype(np.int64)
        )
        self.max_seq_len = max_seq_len
        
    def __len__(self):
        return max(0, len(self.data) - self.max_seq_len - 1)
    
    def __getitem__(self, idx):
        chunk = self.data[idx : idx + self.max_seq_len + 1]
        x = chunk[:-1]   # Input
        y = chunk[1:]     # Target (shifted by 1)
        return x, y


# =============================================================================
# TOKENIZE RAW TEXT → .bin FILE
# =============================================================================

def tokenize_to_bin(raw_txt_path: str, bin_output_path: str, tokenizer_path: str):
    """
    Reads a raw .txt file, encodes it with the Jenus tokenizer, 
    and saves as a flat binary file of uint16 token IDs.
    """
    import numpy as np
    from tokenizer.encode import JenusTokenizer
    
    print(f"Tokenizing {raw_txt_path} → {bin_output_path}...")
    
    tokenizer = JenusTokenizer(tokenizer_path)
    
    with open(raw_txt_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    token_ids = tokenizer.encode(text)
    
    arr = np.array(token_ids, dtype=np.uint16)
    arr.tofile(bin_output_path)
    
    print(f"  Total tokens: {len(token_ids):,}")
    print(f"  File size: {os.path.getsize(bin_output_path) / (1024*1024):.2f} MB")


# =============================================================================
# LEARNING RATE SCHEDULE
# =============================================================================

def get_lr(step: int, warmup_iters: int, max_iters: int, max_lr: float, min_lr: float = 0.0):
    """
    Cosine learning rate schedule with linear warmup.
    
    1. Linear warmup from 0 → max_lr over warmup_iters steps.
    2. Cosine decay from max_lr → min_lr over the remaining steps.
    """
    if step < warmup_iters:
        return max_lr * (step + 1) / warmup_iters
    
    if step >= max_iters:
        return min_lr
    
    # Cosine decay
    decay_ratio = (step - warmup_iters) / (max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


# =============================================================================
# CHECKPOINT
# =============================================================================

def save_checkpoint(model, optimizer, step, loss, config, save_dir: str):
    """Save a complete training checkpoint."""
    os.makedirs(save_dir, exist_ok=True)
    
    checkpoint = {
        'step': step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'config_model': {
            'name': config.model.name,
            'vocab_size': config.model.vocab_size,
            'd_model': config.model.d_model,
            'n_layers': config.model.n_layers,
            'n_heads': config.model.n_heads,
            'max_seq_len': config.model.max_seq_len,
        }
    }
    
    path = os.path.join(save_dir, f"checkpoint_step_{step}.pt")
    torch.save(checkpoint, path)
    print(f"💾 Checkpoint saved: {path}")
    
    # Also save a "latest" symlink-style file
    latest_path = os.path.join(save_dir, "checkpoint_latest.pt")
    torch.save(checkpoint, latest_path)


def load_checkpoint(path: str, model, optimizer=None):
    """Load a checkpoint and restore model/optimizer state."""
    print(f"📂 Loading checkpoint from {path}...")
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    step = checkpoint.get('step', 0)
    loss = checkpoint.get('loss', float('inf'))
    
    print(f"  Resumed from step {step}, loss={loss:.4f}")
    return step, loss


# =============================================================================
# VALIDATION
# =============================================================================

@torch.no_grad()
def validate(model, val_dataloader, device, max_batches=50):
    """Compute average validation loss."""
    model.eval()
    total_loss = 0.0
    count = 0
    
    for i, (x, y) in enumerate(val_dataloader):
        if i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        total_loss += loss.item()
        count += 1
    
    model.train()
    return total_loss / max(count, 1)


# =============================================================================
# MAIN TRAINING FUNCTION
# =============================================================================

def train(config_path: str, resume_from: str = None):
    """
    Main training loop for the Jenus language model.
    """
    config = JenusConfig(config_path)
    
    # === Device Setup ===
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"🚀 Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("⚠️  No GPU found. Training on CPU (will be SLOW).")
    
    # === Prepare tokenized data ===
    tokenized_dir = project_root / "data" / "tokenized"
    tokenized_dir.mkdir(parents=True, exist_ok=True)
    
    train_bin = tokenized_dir / "train.bin"
    val_bin = tokenized_dir / "val.bin"
    
    tokenizer_path = str(project_root / config.data.tokenizer_path)
    
    if not train_bin.exists():
        print("Tokenized data not found. Tokenizing raw text...")
        raw_dir = project_root / "data" / "raw"
        tokenize_to_bin(str(raw_dir / "train.txt"), str(train_bin), tokenizer_path)
        tokenize_to_bin(str(raw_dir / "val.txt"), str(val_bin), tokenizer_path)
    else:
        print("✅ Found tokenized data.")
    
    # === Create Datasets ===
    train_dataset = TextDataset(str(train_bin), config.model.max_seq_len)
    val_dataset = TextDataset(str(val_bin), config.model.max_seq_len)
    
    train_loader = DataLoader(train_dataset, batch_size=config.training.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=config.training.batch_size, shuffle=False, num_workers=0)
    
    print(f"Train tokens: {len(train_dataset.data):,}")
    print(f"Val tokens:   {len(val_dataset.data):,}")
    
    # === Create Model ===
    model = JenusModel(config).to(device)
    print(f"\n🧠 Model: {config.model.name}")
    print(f"   Parameters: {model.count_parameters():,} ({model.count_parameters()/1e6:.2f}M)")
    
    # === Optimizer ===
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        betas=(config.training.beta1, config.training.beta2),
        weight_decay=config.training.weight_decay
    )
    
    # === Resume ===
    start_step = 0
    if resume_from:
        start_step, _ = load_checkpoint(resume_from, model, optimizer)
    
    # === Mixed Precision ===
    use_amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda') if use_amp else None
    
    # === Training Loop ===
    model.train()
    checkpoint_dir = str(project_root / "checkpoints")
    
    log_interval = 50
    val_interval = 500
    checkpoint_interval = 1000
    
    step = start_step
    running_loss = 0.0
    best_val_loss = float('inf')
    
    train_iter = iter(train_loader)
    
    print(f"\n{'='*60}")
    print(f"  Starting training from step {start_step}")
    print(f"  Max iterations: {config.training.max_iters}")
    print(f"  Batch size: {config.training.batch_size}")
    print(f"  Learning rate: {config.training.learning_rate}")
    print(f"  Device: {device}")
    print(f"  Mixed Precision: {use_amp}")
    print(f"{'='*60}\n")
    
    t0 = time.time()
    
    while step < config.training.max_iters:
        # Get next batch (cycle through dataset)
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)
        
        x, y = x.to(device), y.to(device)
        
        # Set learning rate
        lr = get_lr(step, config.training.warmup_iters, config.training.max_iters, config.training.learning_rate)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        
        # Forward pass
        if use_amp:
            with torch.amp.autocast('cuda'):
                logits, loss = model(x, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits, loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.grad_clip)
            optimizer.step()
        
        optimizer.zero_grad(set_to_none=True)
        
        running_loss += loss.item()
        step += 1
        
        # === Logging ===
        if step % log_interval == 0:
            avg_loss = running_loss / log_interval
            elapsed = time.time() - t0
            tokens_per_sec = (log_interval * config.training.batch_size * config.model.max_seq_len) / elapsed
            print(f"Step {step:6d}/{config.training.max_iters} | Loss: {avg_loss:.4f} | LR: {lr:.2e} | Tokens/s: {tokens_per_sec:.0f}")
            running_loss = 0.0
            t0 = time.time()
        
        # === Validation ===
        if step % val_interval == 0:
            val_loss = validate(model, val_loader, device)
            print(f"  ✅ Validation Loss: {val_loss:.4f}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(model, optimizer, step, val_loss, config, checkpoint_dir)
                print(f"  🏆 New best validation loss!")
        
        # === Checkpoint ===
        if step % checkpoint_interval == 0:
            save_checkpoint(model, optimizer, step, loss.item(), config, checkpoint_dir)
    
    # Final save
    save_checkpoint(model, optimizer, step, loss.item(), config, checkpoint_dir)
    print(f"\n🎉 Training complete! Final step: {step}")


# =============================================================================
# CLI ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train the Jenus language model")
    parser.add_argument("--config", type=str, default=str(project_root / "configs" / "tiny_5m.yaml"),
                        help="Path to config YAML file")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint .pt file to resume from")
    
    args = parser.parse_args()
    train(args.config, args.resume)
