from dataclasses import dataclass


@dataclass
class ModelConfig:
    model_name: str = "YUGMA"
    vocab_size: int = 128
    block_size: int = 128
    embedding_dim: int = 64
    num_heads: int = 4
    num_layers: int = 2
    ffn_multiplier: int = 4
    dropout: float = 0.0
    device: str = "cpu"
