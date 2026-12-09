"""
Jenus AI — Basic Evaluation Suite
===================================
Tests to measure model quality across training versions.

This file contains a FIXED set of prompts. 
By running these same prompts on every version of the model,
you can track improvement over time.

IMPORTANT DISTINCTION:
- This is MODEL EVALUATION, not training.
- We are NOT updating weights here. We are testing the model.
"""

import sys
from pathlib import Path

import torch

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from model.config import JenusConfig
from model.model import JenusModel
from tokenizer.encode import JenusTokenizer


# Fixed evaluation prompts — NEVER include these in training data
EVAL_PROMPTS = {
    "completion": [
        "Once upon a time, there was a",
        "The cat sat on the",
        "She walked into the room and",
        "The sun was setting over the",
        "He picked up the book and",
    ],
    "knowledge": [
        "The capital of France is",
        "Water is made of",
        "The Earth revolves around the",
        "Gravity is a force that",
        "The speed of light is approximately",
    ],
    "math": [
        "2 + 2 =",
        "10 * 5 =",
        "The square root of 9 is",
        "If x = 3 and y = 4, then x + y =",
    ],
    "reasoning": [
        "If all dogs are animals, and Buddy is a dog, then Buddy is",
        "The opposite of hot is",
        "A triangle has how many sides?",
    ],
}


def evaluate_model(checkpoint_path: str, config_path: str, tokenizer_path: str):
    """Run the evaluation suite and print results."""
    config = JenusConfig(config_path)
    model = JenusModel(config)
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    step = checkpoint.get('step', '?')
    
    tokenizer = JenusTokenizer(tokenizer_path)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    print(f"\n{'='*60}")
    print(f"  Jenus AI — Evaluation Report")
    print(f"  Checkpoint Step: {step}")
    print(f"  Model: {config.model.name}")
    print(f"  Parameters: {model.count_parameters()/1e6:.2f}M")
    print(f"{'='*60}\n")
    
    results = {}
    
    for category, prompts in EVAL_PROMPTS.items():
        print(f"\n--- {category.upper()} ---")
        category_results = []
        
        for prompt in prompts:
            token_ids = tokenizer.encode(prompt)
            input_tensor = torch.tensor([token_ids], dtype=torch.long, device=device)
            
            with torch.no_grad():
                output_ids = model.generate(
                    input_tensor,
                    max_new_tokens=30,
                    temperature=0.7,
                    top_k=30
                )
            
            generated_ids = output_ids[0, len(token_ids):].tolist()
            eos_id = tokenizer.eos_id
            if eos_id is not None and eos_id in generated_ids:
                generated_ids = generated_ids[:generated_ids.index(eos_id)]
            
            response = tokenizer.decode(generated_ids).strip()
            
            print(f"  Prompt: \"{prompt}\"")
            print(f"  Output: \"{response}\"")
            print()
            
            category_results.append({
                'prompt': prompt,
                'response': response
            })
        
        results[category] = category_results
    
    print(f"\n{'='*60}")
    print(f"  Evaluation complete. Save these results to compare across versions.")
    print(f"{'='*60}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate the Jenus model")
    parser.add_argument("--checkpoint", type=str,
                        default=str(project_root / "checkpoints" / "checkpoint_latest.pt"))
    parser.add_argument("--config", type=str,
                        default=str(project_root / "configs" / "tiny_5m.yaml"))
    parser.add_argument("--tokenizer", type=str,
                        default=str(project_root / "tokenizer" / "jenus-bpe.json"))
    
    args = parser.parse_args()
    evaluate_model(args.checkpoint, args.config, args.tokenizer)
