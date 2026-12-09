"""
Jenus AI — Local Inference & Chat (From Scratch)
==================================================
A simple command-line chat interface to talk to your trained Jenus model.

USAGE:
  python inference/chat.py --checkpoint checkpoints/checkpoint_latest.pt

At the beginning, the model will produce TERRIBLE output.
That is expected! A 5M parameter model trained for a few thousand steps
is literally a baby. It will gradually improve as you train more.
"""

import sys
from pathlib import Path

import torch

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from model.config import JenusConfig
from model.model import JenusModel
from tokenizer.encode import JenusTokenizer


def load_model(checkpoint_path: str, config_path: str):
    """Load a trained Jenus model from a checkpoint."""
    config = JenusConfig(config_path)
    
    model = JenusModel(config)
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    step = checkpoint.get('step', '?')
    loss = checkpoint.get('loss', '?')
    print(f"✅ Loaded model from step {step} (loss: {loss})")
    
    model.eval()
    return model, config


def chat(checkpoint_path: str, config_path: str, tokenizer_path: str):
    """Interactive chat loop."""
    model, config = load_model(checkpoint_path, config_path)
    tokenizer = JenusTokenizer(tokenizer_path)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    print(f"\n{'='*50}")
    print(f"  🧠 Jenus AI — Local Chat")
    print(f"  Model: {config.model.name}")
    print(f"  Parameters: {model.count_parameters()/1e6:.2f}M")
    print(f"  Device: {device}")
    print(f"  Type 'quit' to exit.")
    print(f"{'='*50}\n")
    
    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break
            
        if user_input.lower() in ('quit', 'exit', 'q'):
            print("Goodbye!")
            break
            
        if not user_input:
            continue
        
        # Encode the user's input
        token_ids = tokenizer.encode(user_input)
        input_tensor = torch.tensor([token_ids], dtype=torch.long, device=device)
        
        # Generate response
        with torch.no_grad():
            output_ids = model.generate(
                input_tensor,
                max_new_tokens=128,
                temperature=0.8,
                top_k=40
            )
        
        # Decode the generated tokens (skip the input tokens)
        generated_ids = output_ids[0, len(token_ids):].tolist()
        
        # Stop at <|endoftext|> if present
        eos_id = tokenizer.eos_id
        if eos_id is not None and eos_id in generated_ids:
            generated_ids = generated_ids[:generated_ids.index(eos_id)]
        
        response = tokenizer.decode(generated_ids)
        
        print(f"Jenus: {response}\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Chat with your trained Jenus model")
    parser.add_argument("--checkpoint", type=str, 
                        default=str(project_root / "checkpoints" / "checkpoint_latest.pt"),
                        help="Path to model checkpoint")
    parser.add_argument("--config", type=str,
                        default=str(project_root / "configs" / "tiny_5m.yaml"),
                        help="Path to config YAML")
    parser.add_argument("--tokenizer", type=str,
                        default=str(project_root / "tokenizer" / "jenus-bpe.json"),
                        help="Path to trained tokenizer")
    
    args = parser.parse_args()
    chat(args.checkpoint, args.config, args.tokenizer)
