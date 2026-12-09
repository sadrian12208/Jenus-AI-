"""
Jenus AI — Local Decision Engine (Custom Intent Model & Regex)
Uses our custom trained IntentModel for classification.
In baby state (untrained), it falls back to regex.
"""
import re
import os
import sys
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.intent_model import IntentModel, INTENT_CLASSES

# --- Global Intent Model State ---
_intent_model = None
_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
_is_trained = False

def init_intent_model():
    global _intent_model, _is_trained
    if _intent_model is not None:
        return
        
    print("[Decision Engine] Initializing Custom Intent Model...")
    _intent_model = IntentModel(vocab_size=1000).to(_device) # Using dummy vocab size for now
    
    checkpoint_path = PROJECT_ROOT / "checkpoints" / "intent_model_latest.pt"
    if checkpoint_path.exists():
        try:
            checkpoint = torch.load(checkpoint_path, map_location=_device)
            _intent_model.load_state_dict(checkpoint['model_state_dict'])
            _is_trained = True
            print("[Decision Engine] Loaded trained intent model!")
        except Exception as e:
            print(f"[Decision Engine] Could not load intent model weights: {e}")
            _is_trained = False
    else:
        print("[Decision Engine] Intent Model is in BABY STATE (Untrained). Will use regex fallback.")
        _is_trained = False
        
    _intent_model.eval()

def classify_intent(user_message: str) -> list[dict]:
    """
    Classify intent using Custom Neural Network.
    Falls back to regex if not trained.
    """
    init_intent_model()
    query = user_message.lower().strip()
    actions = []
    
    # BABY STATE FALLBACK: Regex routing
    if not _is_trained:
        return _regex_fallback(query)
        
    # TODO: Tokenize query and pass through _intent_model
    # For now, if trained, we will implement the forward pass logic here.
    # Currently passing to regex fallback if not fully implemented.
    return _regex_fallback(query)

def _regex_fallback(query: str) -> list[dict]:
    actions = []
    
    # 1. Image Generation
    img_match = re.search(r"(?:generate|create|draw|make)(?: an?)? image of (.*)", query)
    if img_match:
        actions.append({"action": "image_gen", "query": img_match.group(1).strip()})
        return actions

    # 2. System / Cursor Control
    sys_match = re.search(r"(?:move|set|put) (?:the )?(?:cursor|mouse) (?:to )?(.*)", query)
    if sys_match:
        actions.append({"action": "system", "query": f"cursor {sys_match.group(1).strip()}"})
        return actions
        
    if re.search(r"(volume up|increase volume|louder)", query):
        actions.append({"action": "system", "query": "volume up"})
        return actions
        
    if re.search(r"(volume down|decrease volume|softer)", query):
        actions.append({"action": "system", "query": "volume down"})
        return actions
        
    if re.search(r"(mute|unmute)", query):
        actions.append({"action": "system", "query": "mute"})
        return actions

    if re.search(r"(take a screenshot|screenshot)", query):
        actions.append({"action": "system", "query": "screenshot"})
        return actions

    if re.search(r"(system info|sys info|pc info)", query):
        actions.append({"action": "system", "query": "system info"})
        return actions

    # 3. App Open/Close
    app_open_match = re.search(r"(?:can you )?(?:please )?(?:open|launch|start)(?: app)? (.*)", query)
    if app_open_match:
        app = app_open_match.group(1).strip()
        # If it's a website or search
        if app.startswith("youtube"):
            actions.append({"action": "app_open", "query": "youtube"})
        elif app.startswith("google"):
            actions.append({"action": "app_open", "query": "google"})
        else:
            actions.append({"action": "app_open", "query": app})
        return actions

    app_close_match = re.search(r"(?:close|kill|stop)(?: app)? (.*)", query)
    if app_close_match:
        actions.append({"action": "app_close", "query": app_close_match.group(1).strip()})
        return actions

    # 4. Search and Media
    yt_search = re.search(r"(?:search youtube for|play on youtube) (.*)", query)
    if yt_search:
        actions.append({"action": "youtube_search", "query": yt_search.group(1).strip()})
        return actions

    google_search = re.search(r"search google for (.*)", query)
    if google_search:
        actions.append({"action": "google_search", "query": google_search.group(1).strip()})
        return actions

    play_match = re.search(r"(?:play|listen to) (.*)", query)
    if play_match:
        actions.append({"action": "play_music", "query": play_match.group(1).strip()})
        return actions

    # 5. File Operations
    read_match = re.search(r"(?:read|show|view)(?: file)? (.*)", query)
    if read_match:
        path = read_match.group(1).strip()
        if "file" not in path:
            actions.append({"action": "file_read", "query": path})
            return actions

    if re.search(r"(list files|show files|what files)", query):
        actions.append({"action": "file_list", "query": "."})
        return actions

    if query in ["exit", "quit", "bye", "goodbye"]:
        actions.append({"action": "exit", "query": "bye"})
        return actions

    # 6. Default Fallback
    # If no pattern matches, send it to the Custom Jenus Model (Chat)
    actions.append({"action": "chat", "query": query})
    
    return actions

if __name__ == "__main__":
    while True:
        try:
            user_input = input(">>> ")
            if not user_input.strip():
                continue
            result = classify_intent(user_input)
            for action in result:
                print(f"  → {action['action']}: {action['query']}")
        except KeyboardInterrupt:
            break
