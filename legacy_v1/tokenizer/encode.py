import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from tokenizers import Tokenizer

class JenusTokenizer:
    def __init__(self, tokenizer_path: str):
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        
        # Get token IDs for special tokens
        self.eos_id = self.tokenizer.token_to_id("<|endoftext|>")
        self.pad_id = self.tokenizer.token_to_id("<|pad|>")
        
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """Convert text into token IDs."""
        encoding = self.tokenizer.encode(text)
        ids = encoding.ids
        
        if add_special_tokens:
            ids = ids + [self.eos_id]
            
        return ids
        
    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        """Convert token IDs back into text."""
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

if __name__ == "__main__":
    tokenizer_path = project_root / "tokenizer" / "jenus-bpe.json"
    
    if not tokenizer_path.exists():
        print("Tokenizer file not found. Run train_tokenizer.py first.")
        sys.exit(1)
        
    jt = JenusTokenizer(str(tokenizer_path))
    
    test_text = "Hello, I am Jenus, a custom language model."
    encoded = jt.encode(test_text)
    decoded = jt.decode(encoded)
    
    print(f"Original Text: {test_text}")
    print(f"Encoded IDs: {encoded}")
    print(f"Length: {len(encoded)} tokens")
    print(f"Decoded Text: {decoded}")
