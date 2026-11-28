from dataclasses import dataclass
import math
import re
import torch
import torch.nn.functional as F

from .config import ModelConfig
from .model import MyAIModel
from .tokenizer import CharacterTokenizer


@dataclass
class KnowledgeEntry:
    topic: str
    keywords: tuple[str, ...]
    summary: str
    details: str


_BASE_KNOWLEDGE: list[KnowledgeEntry] = [
    KnowledgeEntry(
        topic="Self-Attention",
        keywords=("attention", "self-attention", "qkv", "query", "key", "value", "head", "multi-head"),
        summary="Self-attention lets each token weigh every previous token in the sequence using Query, Key, and Value projections.",
        details="In model/attention.py, CausalSelfAttention splits the embedding into heads, computes scaled dot-product scores (Q @ K^T / sqrt(d_k)), applies a lower-triangular causal mask so future tokens cannot leak, and blends Value vectors via softmax weights.",
    ),
    KnowledgeEntry(
        topic="Transformer Architecture",
        keywords=("transformer", "block", "layernorm", "residual", "feedforward", "mlp", "gelu", "decoder"),
        summary="A decoder-only Transformer stacks LayerNorm, CausalSelfAttention, residual skip connections, and a GELU FeedForward network.",
        details="Each TransformerBlock in model/transformer.py applies pre-normalization (x + attn(ln1(x))) followed by (x + ffn(ln2(x))), allowing gradients to flow cleanly across layers.",
    ),
    KnowledgeEntry(
        topic="Tokenization",
        keywords=("token", "tokenizer", "tokenize", "encode", "decode", "vocab", "vocabulary", "character"),
        summary="Tokenization maps raw text into integer IDs that the neural network can index into embedding vectors.",
        details="CharacterTokenizer in model/tokenizer.py builds sorted character-to-index (stoi) and index-to-character (itos) lookup tables directly from the training corpus.",
    ),
    KnowledgeEntry(
        topic="Embeddings",
        keywords=("embedding", "embeddings", "vector", "position", "positional", "representation"),
        summary="Embeddings convert discrete token IDs and sequence positions into dense continuous vectors.",
        details="MyAIModel combines TokenEmbedding (model/embeddings.py) with learned positional embeddings up to block_size so the Transformer knows both token identity and order.",
    ),
    KnowledgeEntry(
        topic="Training & Loss",
        keywords=("train", "training", "loss", "cross_entropy", "gradient", "backprop", "adam", "optimizer", "epoch"),
        summary="Autoregressive language models train by predicting the next token at every position and minimizing cross-entropy loss.",
        details="During training, inputs x[:, :-1] predict targets x[:, 1:]. AdamW updates the embedding, attention, and linear head weights to reduce next-token perplexity.",
    ),
    KnowledgeEntry(
        topic="Neural Networks & AI",
        keywords=("ai", "artificial intelligence", "neural", "deep learning", "pytorch", "machine learning", "llm"),
        summary="Neural language models learn statistical and structural patterns across text directly in PyTorch tensors without relying on external APIs.",
        details="This project builds its own local AI stack: an intent router, tool execution, session memory, and a PyTorch decoder-only Transformer (MyAIModel).",
    ),
    KnowledgeEntry(
        topic="Python & Software Engineering",
        keywords=("python", "code", "function", "class", "api", "backend", "server", "react", "typescript", "frontend"),
        summary="Clean modular software separates routing, tools, neural inference, HTTP transport, and UI state into focused components.",
        details="Here, server.py exposes /api/chat over Python's ThreadingHTTPServer, core/engine.py orchestrates tools and MyAIModel, and frontend/ renders the React + TypeScript chat interface.",
    ),
]

_TRAINING_CORPUS = "\n".join(
    [
        "User: hello\nAI: Hello! I am my-ai, your local PyTorch assistant.",
        "User: what is attention?\nAI: Self-attention compares queries and keys with a causal mask to mix token values.",
        "User: how does a transformer work?\nAI: A transformer stacks causal self-attention and feedforward layers with residual connections.",
        "User: what is a tokenizer?\nAI: A tokenizer converts text characters into integer token IDs for embeddings.",
        "User: how do embeddings work?\nAI: Embeddings map token IDs and positions into dense vectors.",
        "User: how does training work?\nAI: Training minimizes cross-entropy loss on next-token prediction using AdamW.",
    ]
)


def generate_tokens(
    model: MyAIModel,
    token_ids: torch.Tensor,
    max_new_tokens: int = 32,
    temperature: float = 0.8,
    top_k: int | None = 16,
) -> torch.Tensor:
    """Autoregressively sample token IDs from MyAIModel."""
    model.eval()
    idx = token_ids
    with torch.no_grad():
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -model.config.block_size :]
            logits, _ = model(idx_cond)
            next_logits = logits[:, -1, :] / max(temperature, 1e-4)

            if top_k is not None and 0 < top_k < next_logits.size(-1):
                values, _ = torch.topk(next_logits, top_k)
                cutoff = values[:, [-1]]
                next_logits = next_logits.masked_fill(next_logits < cutoff, float("-inf"))

            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
    return idx


class LocalNeuralEngine:
    """Self-contained PyTorch Transformer + local semantic retrieval engine (no external API keys)."""

    def __init__(self):
        self.learned_facts: list[str] = []
        self.corpus_text = _TRAINING_CORPUS + "\n" + " ".join(
            f"{e.topic}: {e.summary} {e.details}" for e in _BASE_KNOWLEDGE
        )
        self.tokenizer = CharacterTokenizer(self.corpus_text)
        self.config = ModelConfig(
            vocab_size=self.tokenizer.vocab_size,
            block_size=96,
            embedding_dim=48,
            num_heads=4,
            num_layers=2,
            dropout=0.0,
        )
        torch.manual_seed(42)
        self.model = MyAIModel(self.config)
        self.training_steps = 0
        self.last_loss: float | None = None
        self._warm_start(steps=25)

    def _encode_safe(self, text: str) -> list[int]:
        fallback_id = self.tokenizer.stoi.get(" ", 0)
        return [self.tokenizer.stoi.get(ch, fallback_id) for ch in text]

    def _warm_start(self, steps: int = 25, lr: float = 3e-3) -> float:
        encoded = self._encode_safe(self.corpus_text)
        if len(encoded) <= 2:
            return 0.0

        data = torch.tensor(encoded, dtype=torch.long)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr)
        self.model.train()

        seq_len = min(48, len(data) - 1)
        loss_val = 0.0
        for step in range(steps):
            start = (step * 17) % (len(data) - seq_len - 1)
            x = data[start : start + seq_len].unsqueeze(0)
            y = data[start + 1 : start + 1 + seq_len].unsqueeze(0)
            optimizer.zero_grad(set_to_none=True)
            _, loss = self.model(x, y)
            assert loss is not None
            loss.backward()
            optimizer.step()
            loss_val = float(loss.item())

        self.training_steps += steps
        self.last_loss = round(loss_val, 4)
        self.model.eval()
        return self.last_loss

    def train_on_text(self, text: str, steps: int = 15) -> dict[str, float | int]:
        cleaned = text.strip()
        if cleaned:
            self.learned_facts.append(cleaned)
            self.corpus_text = f"{self.corpus_text}\nFact: {cleaned}"
        loss = self._warm_start(steps=steps)
        return {
            "steps_run": steps,
            "total_steps": self.training_steps,
            "loss": loss,
            "params": self.model.parameter_count(),
        }

    def _tokenize_words(self, text: str) -> list[str]:
        return re.findall(r"[a-z0-9_'-]+", text.lower())

    def _retrieve_knowledge(self, query: str) -> list[tuple[float, str, str]]:
        query_words = self._tokenize_words(query)
        if not query_words:
            return []

        docs: list[tuple[str, str, list[str]]] = []
        for entry in _BASE_KNOWLEDGE:
            doc_words = self._tokenize_words(
                f"{entry.topic} {' '.join(entry.keywords)} {entry.summary} {entry.details}"
            )
            docs.append((entry.topic, f"{entry.summary} {entry.details}", doc_words))

        for idx, fact in enumerate(self.learned_facts, start=1):
            docs.append((f"Learned Fact #{idx}", fact, self._tokenize_words(fact)))

        vocab = sorted(set(query_words).union(*(d[2] for d in docs)))
        word_to_idx = {w: i for i, w in enumerate(vocab)}

        # Compute TF-IDF vectors in PyTorch tensors
        num_docs = len(docs)
        doc_matrix = torch.zeros((num_docs, len(vocab)), dtype=torch.float32)
        for row, (_, _, words) in enumerate(docs):
            for w in words:
                doc_matrix[row, word_to_idx[w]] += 1.0

        df = (doc_matrix > 0).sum(dim=0).float()
        idf = torch.log((num_docs + 1.0) / (df + 1.0)) + 1.0
        tfidf_docs = F.normalize(doc_matrix * idf, p=2, dim=1)

        q_vec = torch.zeros((1, len(vocab)), dtype=torch.float32)
        for w in query_words:
            if w in word_to_idx:
                q_vec[0, word_to_idx[w]] += 1.0
        q_tfidf = F.normalize(q_vec * idf, p=2, dim=1)

        sims = (tfidf_docs @ q_tfidf.T).squeeze(-1)
        ranked: list[tuple[float, str, str]] = []
        for i, score in enumerate(sims.tolist()):
            if score > 0.08:
                ranked.append((score, docs[i][0], docs[i][1]))
        ranked.sort(key=lambda item: item[0], reverse=True)
        return ranked

    def _neural_probe(self, prompt: str, effort: str | None) -> tuple[str, float]:
        """Run a real forward pass + autoregressive sampling step on MyAIModel."""
        encoded = self._encode_safe(prompt[-64:] or " ")
        x = torch.tensor([encoded], dtype=torch.long)
        tokens_to_sample = 12 if effort == "Low" else 28 if effort == "Max Effort" else 18

        self.model.eval()
        with torch.no_grad():
            logits, _ = self.model(x[:, -self.config.block_size :])
            last_probs = F.softmax(logits[:, -1, :], dim=-1)
            entropy = float(-(last_probs * torch.log(last_probs + 1e-9)).sum().item())

        out_ids = generate_tokens(
            self.model,
            x,
            max_new_tokens=tokens_to_sample,
            temperature=0.75,
            top_k=12,
        )
        new_ids = out_ids[0, len(encoded) :].tolist()
        raw_sample = self.tokenizer.decode(new_ids).strip()
        clean_sample = re.sub(r"\s+", " ", raw_sample)
        return clean_sample, round(entropy, 3)

    def _compose_code_or_howto(self, message: str) -> str | None:
        lower = message.lower()
        if "python" in lower and any(k in lower for k in ("function", "example", "code", "sort", "fibonacci", "reverse")):
            if "fibonacci" in lower:
                return (
                    "Here is an iterative Python Fibonacci function:\n\n"
                    "```python\n"
                    "def fibonacci(n: int) -> list[int]:\n"
                    "    seq = [0, 1]\n"
                    "    for _ in range(2, n):\n"
                    "        seq.append(seq[-1] + seq[-2])\n"
                    "    return seq[:n]\n"
                    "```"
                )
            if "reverse" in lower:
                return (
                    "You can reverse text or a list cleanly in Python with slicing:\n\n"
                    "```python\n"
                    "def reverse_text(value: str) -> str:\n"
                    "    return value[::-1]\n"
                    "```"
                )
        return None

    def generate_reply(
        self,
        message: str,
        context: list[dict[str, str]],
        memories: list[str],
        effort: str | None = None,
    ) -> tuple[str, dict[str, object]]:
        text = message.strip()
        lower = text.lower()
        prior_user_msgs = [m["content"] for m in context[:-1] if m.get("role") == "user"]

        # Handle explicit local training or model inspection commands
        if lower in ("model status", "status", "model info", "architecture"):
            reply = (
                f"**my-ai Local Transformer Status**\n"
                f"- Architecture: {self.config.num_layers} Transformer blocks, "
                f"{self.config.num_heads} attention heads, dim={self.config.embedding_dim}, "
                f"block_size={self.config.block_size}\n"
                f"- Vocabulary: {self.config.vocab_size} characters\n"
                f"- Parameters: {self.model.parameter_count():,}\n"
                f"- Training steps: {self.training_steps} (loss: {self.last_loss})\n"
                f"- Learned facts: {len(self.learned_facts)}"
            )
            return reply, {
                "provider": "my-ai:pytorch-transformer",
                "params": self.model.parameter_count(),
                "loss": self.last_loss,
            }

        if lower.startswith(("learn:", "teach:", "train:")):
            fact = text.split(":", 1)[1].strip()
            if not fact:
                return "Provide text after `learn:` (for example: `learn: Python uses indentation for blocks`).", {
                    "provider": "my-ai:pytorch-trainer"
                }
            stats = self.train_on_text(fact, steps=20)
            return (
                f"Learned and ran {stats['steps_run']} PyTorch AdamW step(s) on \"{fact}\".\n"
                f"Total training steps: {stats['total_steps']} · current loss: {stats['loss']}."
            ), {
                "provider": "my-ai:pytorch-trainer",
                "params": stats["params"],
                "loss": stats["loss"],
            }

        # Run real PyTorch Transformer forward pass + sampling
        neural_sample, entropy = self._neural_probe(text, effort)
        matches = self._retrieve_knowledge(text)
        code_snippet = self._compose_code_or_howto(text)

        name_hint = ""
        for mem in reversed(memories):
            if mem.lower().startswith("your name is "):
                name_hint = mem[len("Your name is ") :].strip()
                break

        if re.fullmatch(r"(?:hi|hello|hey|yo|hola|good\s+(?:morning|afternoon|evening))[!.?]*", lower):
            greet = f"Hi {name_hint}! " if name_hint else "Hello! "
            if prior_user_msgs:
                reply = (
                    f"{greet}We have {len(prior_user_msgs)} previous message(s) in this thread. "
                    f"My local Transformer ({self.model.parameter_count():,} params) is ready—what would you like to ask or teach next?"
                )
            else:
                reply = (
                    f"{greet}I'm **my-ai**, running locally from scratch on your PyTorch Transformer "
                    f"({self.model.parameter_count():,} params, loss {self.last_loss}). "
                    "Ask a question, run math, save memory (`remember ...`), or teach me new facts (`learn: ...`)."
                )
            return reply, {
                "provider": "my-ai:pytorch-transformer",
                "params": self.model.parameter_count(),
                "entropy": entropy,
            }

        if any(p in lower for p in ("previous", "earlier", "last question", "what did i ask", "summarize")):
            if not prior_user_msgs:
                reply = "This is the start of the conversation—no earlier messages yet."
            else:
                listed = "\n".join(f"- {q}" for q in prior_user_msgs[-5:])
                reply = f"Here are your recent prompts in this session:\n{listed}"
            return reply, {"provider": "my-ai:context", "entropy": entropy}

        parts: list[str] = []
        if code_snippet:
            parts.append(code_snippet)

        if matches:
            top_count = 2 if effort == "Max Effort" else 1
            for _, topic, body in matches[:top_count]:
                parts.append(f"**{topic}**: {body}")
        elif not code_snippet:
            # Synthesize a direct dynamic response from query structure + context + memory + PyTorch probe
            question_words = self._tokenize_words(text)
            focus = " ".join(question_words[:6]) if question_words else text
            context_note = (
                f" Continuing from \"{prior_user_msgs[-1][:50]}\","
                if prior_user_msgs
                else ""
            )
            memory_note = (
                f" Keeping your saved note in mind ({memories[-1]})."
                if memories
                else ""
            )
            if text.endswith("?") or lower.startswith(("how ", "why ", "what ", "when ", "explain ", "describe ")):
                parts.append(
                    f"Regarding **{focus}**:{context_note}{memory_note} "
                    f"I ran this through `MyAIModel` ({self.model.parameter_count():,} params, token entropy {entropy}), "
                    f"and I don't yet have a dedicated local knowledge entry for \"{focus}\". "
                    f"You can teach me directly with `learn: <fact about {focus}>` and I will train on it immediately."
                )
            else:
                parts.append(
                    f"Processed \"{text}\"{context_note}{memory_note} with `MyAIModel` "
                    f"({self.config.num_layers} layers, {self.config.num_heads} heads, entropy {entropy}). "
                    f"Next-token continuation sample: `{neural_sample or '...'}`\n\n"
                    "Tip: Use `learn: <fact>` to train me on new domain knowledge, `remember <fact>` for session memory, or `model status` to inspect weights."
                )

        if effort == "Max Effort" and matches and neural_sample:
            parts.append(f"Neural continuation probe (entropy {entropy}): `{neural_sample}`")

        return "\n\n".join(parts), {
            "provider": "my-ai:pytorch-transformer",
            "params": self.model.parameter_count(),
            "entropy": entropy,
            "loss": self.last_loss,
        }
