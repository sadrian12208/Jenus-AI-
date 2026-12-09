import os
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from model.config import JenusConfig
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel

def train_tokenizer(config_path: str):
    config = JenusConfig(config_path)
    vocab_size = config.model.vocab_size
    
    print(f"Initializing Byte-Level BPE Tokenizer (Vocab Size: {vocab_size})...")
    
    # Initialize a tokenizer with Byte-Pair Encoding
    tokenizer = Tokenizer(BPE(unk_token="<|unk|>"))
    
    # The pre-tokenizer splits inputs into bytes, which is great for handling any character/emoji/code
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    
    # We define special tokens. 
    # <|endoftext|> is standard for GPT models to separate documents
    # <|pad|> is for padding sequences to the same length in batches
    special_tokens = ["<|endoftext|>", "<|pad|>", "<|unk|>"]
    
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        show_progress=True
    )
    
    raw_dir = project_root / "data" / "raw"
    files = [str(raw_dir / "train.txt"), str(raw_dir / "val.txt")]
    
    # Check if files exist
    for f in files:
        if not os.path.exists(f):
            print(f"Error: {f} not found. Please run data/prepare_dataset.py first.")
            return

    print("Training tokenizer on data (this might take a few minutes)...")
    tokenizer.train(files, trainer)
    
    # Save the tokenizer
    tokenizer_dir = project_root / "tokenizer"
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    
    save_path = tokenizer_dir / "jenus-bpe.json"
    tokenizer.save(str(save_path))
    print(f"Tokenizer successfully trained and saved to {save_path}!")

if __name__ == "__main__":
    config_file = project_root / "configs" / "tiny_5m.yaml"
    train_tokenizer(str(config_file))
