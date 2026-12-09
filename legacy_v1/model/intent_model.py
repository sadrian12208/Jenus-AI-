"""
Jenus AI — Intent Classifier Model
A custom neural network to classify user commands into actionable intents.
"""
import torch
import torch.nn as nn

INTENT_CLASSES = [
    "chat", "search", "code_read", "code_write", "code_run",
    "file_read", "file_write", "file_list", "file_delete",
    "browser_open", "app_open", "app_close", "system",
    "image_gen", "play_music", "google_search", "youtube_search", "exit"
]

class IntentModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim=64, hidden_dim=128, num_classes=len(INTENT_CLASSES)):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        # Using a simple CNN for text classification
        self.conv1 = nn.Conv1d(embedding_dim, hidden_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.fc = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, x):
        # x: (batch_size, seq_len)
        x = self.embedding(x) # (batch_size, seq_len, embed_dim)
        x = x.permute(0, 2, 1) # (batch_size, embed_dim, seq_len)
        
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        
        # Global max pooling
        x, _ = torch.max(x, dim=2) # (batch_size, hidden_dim)
        
        out = self.fc(x) # (batch_size, num_classes)
        return out
