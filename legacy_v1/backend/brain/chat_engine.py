"""
Jenus AI — Local Chat Engine
Fully disconnected from Groq/External APIs.
Runs locally using the custom Jenus PyTorch model.
"""

import sys
import torch
import random
import string
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.brain.memory import Memory, get_realtime_info
from model.config import JenusConfig
from model.model import JenusModel
from tokenizer.encode import JenusTokenizer

# --- Global Model State ---
_model = None
_tokenizer = None
_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def init_local_model():
    """Initializes the local Jenus model and tokenizer."""
    global _model, _tokenizer
    
    if _model is not None:
        return  # Already loaded
        
    print("[Jenus Brain] Initializing Local Custom Model...")
    
    # Load Tokenizer
    tokenizer_path = PROJECT_ROOT / "tokenizer" / "jenus-bpe.json"
    _tokenizer = JenusTokenizer(str(tokenizer_path))
    
    # Check for trained checkpoint
    checkpoint_path = PROJECT_ROOT / "checkpoints" / "checkpoint_latest.pt"
    
    if checkpoint_path.exists():
        print(f"[Jenus Brain] Loading trained weights from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        # Assuming the config is saved in the checkpoint or we load a default
        # For safety, let's load a default tiny config if we don't know the exact one
        config_path = PROJECT_ROOT / "configs" / "tiny_5m.yaml"
        config = JenusConfig(str(config_path))
        _model = JenusModel(config)
        _model.load_state_dict(checkpoint['model_state_dict'])
    else:
        print("[Jenus Brain] No trained checkpoint found. Initializing model with random weights (Baby State).")
        # Initialize a default tiny model with random weights
        config_path = PROJECT_ROOT / "configs" / "tiny_5m.yaml"
        config = JenusConfig(str(config_path))
        _model = JenusModel(config)
        
    _model = _model.to(_device)
    _model.eval()
    print("[Jenus Brain] Local Model Ready!")


def _format_response(text: str) -> str:
    """Clean up response text."""
    text = text.replace("</s>", "")
    lines = text.split("\n")
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def chat(query: str, memory: Memory, stream: bool = False):
    """
    Generate response using the local Jenus Model.
    """
    init_local_model()
    
    # Save user query to memory
    memory.add_message("user", query)
    
    # Formulate input for the model
    # A highly simplified prompt structure for our custom model
    prompt = f"User: {query}\nJenus:"
    
    token_ids = _tokenizer.encode(prompt)
    input_tensor = torch.tensor([token_ids], dtype=torch.long, device=_device)
    
    # Generate response
    with torch.no_grad():
        output_ids = _model.generate(
            input_tensor,
            max_new_tokens=150,
            temperature=0.8,
            top_k=40
        )
        
    # Decode the newly generated tokens
    generated_ids = output_ids[0, len(token_ids):].tolist()
    
    # Stop at EOS if present
    eos_id = _tokenizer.eos_id
    if eos_id is not None and eos_id in generated_ids:
        generated_ids = generated_ids[:generated_ids.index(eos_id)]
        
    full_response = _tokenizer.decode(generated_ids)
    full_response = _format_response(full_response)
    
    # If the response is totally empty (can happen with an untrained model), add a fallback gibberish
    if not full_response.strip():
        full_response = "".join(random.choices(string.ascii_lowercase + " ", k=20))
        
    # Save to memory
    memory.add_message("assistant", full_response)
    memory.log_task("chat", query, full_response)
    
    if stream:
        # Simulate streaming for the local model chunk by chunk
        words = full_response.split(" ")
        for i, word in enumerate(words):
            yield word + (" " if i < len(words) - 1 else "")
    else:
        yield full_response


def chat_sync(query: str, memory: Memory) -> str:
    """Synchronous version of chat."""
    result = ""
    for chunk in chat(query, memory, stream=False):
        result = chunk
    return result


def write_content(topic: str, memory: Memory) -> str:
    """Write content locally."""
    prompt = f"Write about:\n\n{topic}"
    return chat_sync(prompt, memory)


if __name__ == "__main__":
    mem = Memory(session_id="test")
    while True:
        try:
            user_input = input("You >>> ")
            if not user_input.strip():
                continue
            print("Jenus: ", end="", flush=True)
            for chunk in chat(user_input, mem, stream=True):
                print(chunk, end="", flush=True)
            print("\n")
        except KeyboardInterrupt:
            break
