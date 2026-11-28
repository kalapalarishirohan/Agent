import os
import torch

from model.config import ModelConfig
from model.model import MyAIModel
from model.states_data import build_states_training_corpus
from model.tokenizer import CharacterTokenizer

DEFAULT_CHECKPOINT_PATH = os.path.join(
    os.path.dirname(__file__), "checkpoints", "my_ai_states.pt"
)

BASE_DIALOGUE_CORPUS = "\n".join(
    [
        "User: hello\nAI: Hello! I am my-ai, your local PyTorch assistant trained on states and AI knowledge.",
        "User: what is attention?\nAI: Self-attention compares queries and keys with a causal mask to mix token values.",
        "User: how does a transformer work?\nAI: A transformer stacks causal self-attention and feedforward layers with residual connections.",
        "User: what is a tokenizer?\nAI: A tokenizer converts text characters into integer token IDs for embeddings.",
        "User: how do embeddings work?\nAI: Embeddings map token IDs and positions into dense vectors.",
        "User: how does training work?\nAI: Training minimizes cross-entropy loss on next-token prediction using AdamW.",
    ]
)


def train_states_model(
    steps: int = 240,
    batch_size: int = 8,
    seq_len: int = 64,
    lr: float = 3e-3,
    checkpoint_path: str = DEFAULT_CHECKPOINT_PATH,
) -> dict[str, float | int | str]:
    corpus_text = BASE_DIALOGUE_CORPUS + "\n" + build_states_training_corpus()
    tokenizer = CharacterTokenizer(corpus_text)
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=96,
        embedding_dim=64,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
    )

    torch.manual_seed(42)
    model = MyAIModel(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    data = torch.tensor(tokenizer.encode(corpus_text), dtype=torch.long)
    max_start = max(1, len(data) - seq_len - 1)

    model.train()
    first_loss = None
    last_loss = 0.0

    for step in range(steps):
        starts = torch.randint(0, max_start, (batch_size,))
        x = torch.stack([data[i : i + seq_len] for i in starts])
        y = torch.stack([data[i + 1 : i + 1 + seq_len] for i in starts])

        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        assert loss is not None
        loss.backward()
        optimizer.step()

        last_loss = float(loss.item())
        if first_loss is None:
            first_loss = last_loss

    model.eval()
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    torch.save(
        {
            "config": config.__dict__,
            "vocab_chars": tokenizer.characters,
            "model_state_dict": model.state_dict(),
            "training_steps": steps,
            "first_loss": round(first_loss or last_loss, 4),
            "last_loss": round(last_loss, 4),
        },
        checkpoint_path,
    )

    return {
        "checkpoint": checkpoint_path,
        "vocab_size": config.vocab_size,
        "params": model.parameter_count(),
        "steps": steps,
        "first_loss": round(first_loss or last_loss, 4),
        "last_loss": round(last_loss, 4),
    }


if __name__ == "__main__":
    summary = train_states_model()
    print("Training complete:", summary)
