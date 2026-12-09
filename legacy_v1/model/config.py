import yaml
from dataclasses import dataclass
from pathlib import Path

@dataclass
class ModelConfig:
    name: str
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    max_seq_len: int

@dataclass
class TrainingConfig:
    batch_size: int
    learning_rate: float
    max_iters: int
    weight_decay: float
    beta1: float
    beta2: float
    grad_clip: float
    warmup_iters: int

@dataclass
class DataConfig:
    dataset_name: str
    tokenizer_path: str
    train_split: str
    val_split: str

@dataclass
class SystemConfig:
    device: str
    compile: bool

class JenusConfig:
    def __init__(self, config_path: str):
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
            
        self.model = ModelConfig(**config_dict.get('model', {}))
        self.training = TrainingConfig(**config_dict.get('training', {}))
        self.data = DataConfig(**config_dict.get('data', {}))
        self.system = SystemConfig(**config_dict.get('system', {}))

if __name__ == "__main__":
    # Test loading the config
    config_path = Path(__file__).parent.parent / "configs" / "tiny_5m.yaml"
    config = JenusConfig(str(config_path))
    
    print(f"Loaded config for: {config.model.name}")
    print(f"Embed Dimension: {config.model.d_model}, Layers: {config.model.n_layers}")
    
    # Calculate approximate parameters
    emb_params = config.model.vocab_size * config.model.d_model
    pos_params = config.model.max_seq_len * config.model.d_model
    attn_params = config.model.n_layers * 4 * (config.model.d_model ** 2)
    ffn_params = config.model.n_layers * 2 * config.model.d_model * (4 * config.model.d_model) # Assuming expansion factor 4
    
    total_params = emb_params + pos_params + attn_params + ffn_params
    print(f"Approximate Parameter Count: {total_params / 1_000_000:.2f} Million")
