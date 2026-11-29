from dataclasses import dataclass
import os
import re
import torch
import torch.nn.functional as F

from .config import ModelConfig
from .model import YUGMA
from .states_data import (
    ALL_GEOGRAPHIC_STATES,
    CONCEPTUAL_STATES,
    INDIAN_STATES,
    INDIAN_UNION_TERRITORIES,
    US_STATES,
    StateRecord,
    build_states_training_corpus,
)
from .students_data import STUDENT_TOPICS, build_students_training_corpus
from .tokenizer import CharacterTokenizer
from .train import BASE_DIALOGUE_CORPUS, DEFAULT_CHECKPOINT_PATH, train_yugma_model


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
        details="YUGMA combines TokenEmbedding (model/embeddings.py) with learned positional embeddings up to block_size so the Transformer knows both token identity and order.",
    ),
    KnowledgeEntry(
        topic="Training & Loss",
        keywords=("train", "training", "loss", "cross_entropy", "gradient", "backprop", "adam", "optimizer", "epoch"),
        summary="Autoregressive language models train by predicting the next token at every position and minimizing cross-entropy loss.",
        details="During training, inputs x[:, :-1] predict targets x[:, 1:]. AdamW updates the embedding, attention, and linear head weights to reduce next-token perplexity.",
    ),
    KnowledgeEntry(
        topic="Neural Networks & AI",
        keywords=("ai", "artificial intelligence", "neural", "deep learning", "pytorch", "machine learning", "llm", "yugma"),
        summary="YUGMA is a self-contained PyTorch Transformer trained from scratch without external API keys.",
        details="This project builds its own local AI stack: an intent router, tool execution, session memory, and the YUGMA PyTorch decoder-only Transformer.",
    ),
    KnowledgeEntry(
        topic="Python & Software Engineering",
        keywords=("python", "code", "function", "class", "api", "backend", "server", "react", "typescript", "frontend"),
        summary="Clean modular software separates routing, tools, neural inference, HTTP transport, and UI state into focused components.",
        details="Here, server.py exposes /api/chat over Python's ThreadingHTTPServer, core/engine.py orchestrates tools and YUGMA, and frontend/ renders the React + TypeScript chat interface.",
    ),
]


def generate_tokens(
    model: YUGMA,
    token_ids: torch.Tensor,
    max_new_tokens: int = 32,
    temperature: float = 0.8,
    top_k: int | None = 16,
) -> torch.Tensor:
    """Autoregressively sample token IDs from YUGMA."""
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
    """YUGMA self-contained PyTorch Transformer trained on student & states knowledge."""

    MODEL_NAME = "YUGMA"

    def __init__(self, checkpoint_path: str = DEFAULT_CHECKPOINT_PATH):
        self.checkpoint_path = checkpoint_path
        self.learned_facts: list[str] = []
        self.corpus_text = (
            BASE_DIALOGUE_CORPUS
            + "\n"
            + build_students_training_corpus()
            + "\n"
            + build_states_training_corpus()
        )
        self.training_steps = 0
        self.last_loss: float | None = None

        if os.path.exists(self.checkpoint_path):
            self._load_checkpoint(self.checkpoint_path)
        else:
            train_yugma_model(steps=150, checkpoint_path=self.checkpoint_path)
            self._load_checkpoint(self.checkpoint_path)

    def _load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        cfg_dict = dict(ckpt["config"])
        cfg_dict.setdefault("model_name", self.MODEL_NAME)
        self.config = ModelConfig(**cfg_dict)
        vocab_chars = ckpt["vocab_chars"]

        self.tokenizer = CharacterTokenizer("".join(vocab_chars))
        self.tokenizer.characters = list(vocab_chars)
        self.tokenizer.stoi = {ch: i for i, ch in enumerate(vocab_chars)}
        self.tokenizer.itos = {i: ch for i, ch in enumerate(vocab_chars)}
        self.tokenizer.vocab_size = len(vocab_chars)

        self.model = YUGMA(self.config)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        self.training_steps = int(ckpt.get("training_steps", 0))
        self.last_loss = float(ckpt.get("last_loss", 0.0))

    def _encode_safe(self, text: str) -> list[int]:
        fallback_id = self.tokenizer.stoi.get(" ", 0)
        return [self.tokenizer.stoi.get(ch, fallback_id) for ch in text]

    def _warm_start(self, steps: int = 15, lr: float = 3e-3) -> float:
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

    def _format_state_record(self, rec: StateRecord, focus_field: str | None = None) -> str:
        if focus_field == "capital":
            return (
                f"The capital of **{rec.name}** ({rec.kind}, {rec.country}) is **{rec.capital}** "
                f"(region: {rec.region}, code: `{rec.code}`)."
            )
        if focus_field == "code":
            return f"The official abbreviation/code for **{rec.name}** is **`{rec.code}`** (capital: {rec.capital})."
        if focus_field == "region":
            return f"**{rec.name}** ({rec.kind}) is located in **{rec.region}** ({rec.country}), with capital **{rec.capital}**."
        return (
            f"**{rec.name}** ({rec.kind}, {rec.country} · `{rec.code}`)\n"
            f"- **Capital**: {rec.capital}\n"
            f"- **Region**: {rec.region}\n"
            f"- **About**: {rec.details}"
        )

    def _find_matching_states(self, query: str) -> list[StateRecord]:
        lower = query.lower()
        matches: list[StateRecord] = []
        ordered = sorted(ALL_GEOGRAPHIC_STATES, key=lambda r: len(r.name), reverse=True)
        matched_spans: list[tuple[int, int]] = []

        for rec in ordered:
            pattern = rf"\b{re.escape(rec.name.lower())}\b"
            m = re.search(pattern, lower)
            if m:
                span = m.span()
                if any(not (span[1] <= s[0] or span[0] >= s[1]) for s in matched_spans):
                    continue
                matched_spans.append(span)
                matches.append(rec)

        if not matches:
            for rec in ALL_GEOGRAPHIC_STATES:
                if re.search(rf"\b{re.escape(rec.code)}\b", query):
                    matches.append(rec)
        return matches

    def _resolve_states_query(self, query: str) -> str | None:
        lower = query.lower().strip()

        if "state of matter" in lower or "states of matter" in lower or any(
            w in lower for w in ("solid", "liquid", "plasma", "bose-einstein")
        ):
            return CONCEPTUAL_STATES[0][2]
        if any(p in lower for p in ("react state", "application state", "finite state", "usestate", "state management")):
            return CONCEPTUAL_STATES[1][2]
        if any(p in lower for p in ("hidden state", "state in ai", "state in neural")):
            return CONCEPTUAL_STATES[2][2]
        if "all kinds of states" in lower or "types of states" in lower:
            return (
                "**Types of States Covered by YUGMA**\n"
                f"- **India**: {len(INDIAN_STATES)} States and {len(INDIAN_UNION_TERRITORIES)} Union Territories\n"
                f"- **United States**: {len(US_STATES)} US States\n"
                "- **Physics**: States of Matter (Solid, Liquid, Gas, Plasma, Bose-Einstein Condensate)\n"
                "- **Computing & AI**: Application/UI State, Finite State Machines, and Transformer Hidden States"
            )

        if any(p in lower for p in ("how many states in india", "how many indian states", "number of states in india")):
            return (
                f"India has **{len(INDIAN_STATES)} states** and **{len(INDIAN_UNION_TERRITORIES)} union territories** "
                "(36 total administrative divisions)."
            )
        if any(p in lower for p in ("how many us states", "how many states in the us", "how many states in america", "how many states in usa")):
            return f"The United States has **{len(US_STATES)} states**."
        if any(p in lower for p in ("union territories", "union territory")) and any(
            w in lower for w in ("list", "all", "what are", "name")
        ):
            items = ", ".join(f"{r.name} ({r.capital})" for r in INDIAN_UNION_TERRITORIES)
            return f"**{len(INDIAN_UNION_TERRITORIES)} Indian Union Territories** (with capitals):\n{items}"
        if "indian states" in lower and any(w in lower for w in ("list", "all", "what are", "name")):
            items = ", ".join(f"{r.name} ({r.capital})" for r in INDIAN_STATES)
            return f"**{len(INDIAN_STATES)} Indian States** (with capitals):\n{items}"
        if any(p in lower for p in ("us states", "american states", "united states")) and any(
            w in lower for w in ("list", "all", "what are", "name")
        ):
            items = ", ".join(f"{r.name} ({r.code})" for r in US_STATES)
            return f"**{len(US_STATES)} US States**:\n{items}"

        region_keywords = (
            ("south india", "South India"),
            ("southern india", "South India"),
            ("north india", "North India"),
            ("northern india", "North India"),
            ("northeast india", "Northeast India"),
            ("north east india", "Northeast India"),
            ("east india", "East India"),
            ("west india", "West India"),
            ("central india", "Central India"),
            ("midwest", "Midwest US"),
            ("new england", "New England US"),
            ("southeast", "Southeast US"),
            ("southwest", "Southwest US"),
            ("mountain west", "Mountain West US"),
            ("pacific northwest", "Pacific Northwest US"),
            ("west coast", "West Coast US"),
            ("mid-atlantic", "Mid-Atlantic US"),
            ("south central", "South Central US"),
        )
        if "state" in lower or "states" in lower:
            for needle, canonical_region in region_keywords:
                if needle in lower:
                    matched_region = [
                        r for r in ALL_GEOGRAPHIC_STATES if r.region.lower() == canonical_region.lower()
                    ]
                    if matched_region:
                        listed = "\n".join(
                            f"- **{r.name}** ({r.kind}) — Capital: {r.capital}" for r in matched_region
                        )
                        return f"**States/Territories in {canonical_region}** ({len(matched_region)}):\n{listed}"

        matched_states = self._find_matching_states(query)
        if len(matched_states) >= 2 and any(w in lower for w in ("compare", "difference", "vs", "versus", "and")):
            rows = [self._format_state_record(rec) for rec in matched_states[:3]]
            return "\n\n".join(rows)

        if matched_states:
            rec = matched_states[0]
            if any(w in lower for w in ("capital", "headquarter")):
                return self._format_state_record(rec, focus_field="capital")
            if any(w in lower for w in ("abbreviation", "postal", "code", "short form")):
                return self._format_state_record(rec, focus_field="code")
            if any(w in lower for w in ("region", "where is", "located", "part of")):
                return self._format_state_record(rec, focus_field="region")
            return self._format_state_record(rec)

        if any(w in lower for w in ("capital", "which state", "whose capital", "what state")):
            for rec in sorted(ALL_GEOGRAPHIC_STATES, key=lambda r: len(r.capital), reverse=True):
                cap_clean = rec.capital.split("(")[0].strip().lower()
                if cap_clean and re.search(rf"\b{re.escape(cap_clean)}\b", lower):
                    return (
                        f"**{rec.capital}** is the capital of **{rec.name}** "
                        f"({rec.kind}, {rec.country} · `{rec.code}`, {rec.region})."
                    )

        return None

    def _resolve_student_overview(self, query: str) -> str | None:
        lower = query.lower().strip()
        if any(
            p in lower
            for p in (
                "student topics",
                "all student",
                "help students",
                "what can you help students",
                "student guide",
                "topics for students",
            )
        ):
            by_cat: dict[str, list[str]] = {}
            for t in STUDENT_TOPICS:
                by_cat.setdefault(t.category, []).append(t.title)
            lines = [f"- **{cat}**: {', '.join(titles)}" for cat, titles in by_cat.items()]
            return "**YUGMA Student Knowledge Coverage**\n" + "\n".join(lines)
        return None

    def _retrieve_knowledge(self, query: str) -> list[tuple[float, str, str]]:
        query_words = self._tokenize_words(query)
        if not query_words:
            return []

        docs: list[tuple[str, str, list[str]]] = []
        for topic in STUDENT_TOPICS:
            doc_text = f"[{topic.category}] {topic.summary} {topic.details}"
            kw_text = f"{topic.title} {topic.category} {' '.join(topic.keywords)} {doc_text}"
            docs.append((topic.title, doc_text, self._tokenize_words(kw_text)))

        for entry in _BASE_KNOWLEDGE:
            doc_words = self._tokenize_words(
                f"{entry.topic} {' '.join(entry.keywords)} {entry.summary} {entry.details}"
            )
            docs.append((entry.topic, f"{entry.summary} {entry.details}", doc_words))

        for rec in ALL_GEOGRAPHIC_STATES:
            text = f"{rec.name} ({rec.kind}, {rec.country}, code {rec.code}): Capital {rec.capital}, Region {rec.region}. {rec.details}"
            docs.append((rec.name, text, self._tokenize_words(text)))

        for title, kws, desc in CONCEPTUAL_STATES:
            docs.append((title, desc, self._tokenize_words(f"{title} {kws} {desc}")))

        for idx, fact in enumerate(self.learned_facts, start=1):
            docs.append((f"Learned Fact #{idx}", fact, self._tokenize_words(fact)))

        vocab = sorted(set(query_words).union(*(d[2] for d in docs)))
        word_to_idx = {w: i for i, w in enumerate(vocab)}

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
        """Run a real forward pass + autoregressive sampling step on YUGMA."""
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
        if "python" in lower and any(
            k in lower for k in ("function", "example", "code", "sort", "fibonacci", "reverse")
        ):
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

        if lower in ("model status", "status", "model info", "architecture"):
            reply = (
                f"**{self.MODEL_NAME} Local Transformer Status**\n"
                f"- Checkpoint: `{os.path.basename(self.checkpoint_path)}`\n"
                f"- Architecture: {self.config.num_layers} Transformer blocks, "
                f"{self.config.num_heads} attention heads, dim={self.config.embedding_dim}, "
                f"block_size={self.config.block_size}\n"
                f"- Vocabulary: {self.config.vocab_size} characters\n"
                f"- Parameters: {self.model.parameter_count():,}\n"
                f"- Training steps: {self.training_steps} (loss: {self.last_loss})\n"
                f"- Student domains: {len(STUDENT_TOPICS)} comprehensive student modules\n"
                f"- States indexed: {len(INDIAN_STATES)} Indian States, "
                f"{len(INDIAN_UNION_TERRITORIES)} UTs, {len(US_STATES)} US States, "
                f"+ {len(CONCEPTUAL_STATES)} conceptual state domains\n"
                f"- Learned session facts: {len(self.learned_facts)}"
            )
            return reply, {
                "provider": "YUGMA:pytorch-transformer",
                "params": self.model.parameter_count(),
                "loss": self.last_loss,
            }

        if lower.startswith(("learn:", "teach:", "train:")):
            fact = text.split(":", 1)[1].strip()
            if not fact:
                return (
                    "Provide text after `learn:` (for example: `learn: Python uses indentation for blocks`).",
                    {"provider": "YUGMA:pytorch-trainer"},
                )
            stats = self.train_on_text(fact, steps=20)
            return (
                f'YUGMA learned and ran {stats["steps_run"]} PyTorch AdamW step(s) on "{fact}".\n'
                f'Total training steps: {stats["total_steps"]} · current loss: {stats["loss"]}.'
            ), {
                "provider": "YUGMA:pytorch-trainer",
                "params": stats["params"],
                "loss": stats["loss"],
            }

        neural_sample, entropy = self._neural_probe(text, effort)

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
                    f"**YUGMA** ({self.model.parameter_count():,} params) is ready—ask about student subjects, study tips, exams, interviews, states, or math."
                )
            else:
                reply = (
                    f"{greet}I'm **YUGMA**, your from-scratch PyTorch AI ({self.model.parameter_count():,} params, loss {self.last_loss}) "
                    f"trained across {len(STUDENT_TOPICS)} student modules (study methods, Math, Physics, Chemistry, Biology, CS/DSA, resumes & interviews) "
                    f"and all {len(INDIAN_STATES)} Indian states, {len(INDIAN_UNION_TERRITORIES)} UTs, and {len(US_STATES)} US states."
                )
            return reply, {
                "provider": "YUGMA:pytorch-transformer",
                "params": self.model.parameter_count(),
                "entropy": entropy,
            }

        if any(p in lower for p in ("who are you", "what are you", "what is yugma")):
            reply = (
                f"I am **YUGMA**, a custom PyTorch Transformer ({self.model.parameter_count():,} parameters) built from scratch without external API keys. "
                f"I'm trained on student academics, study strategies, career/interview prep, and all Indian & US states."
            )
            return reply, {
                "provider": "YUGMA:pytorch-transformer",
                "params": self.model.parameter_count(),
                "entropy": entropy,
            }

        if any(p in lower for p in ("previous", "earlier", "last question", "what did i ask", "summarize")):
            if not prior_user_msgs:
                reply = "This is the start of the conversation—no earlier messages yet."
            else:
                listed = "\n".join(f"- {q}" for q in prior_user_msgs[-5:])
                reply = f"Here are your recent prompts in this session:\n{listed}"
            return reply, {"provider": "YUGMA:context", "entropy": entropy}

        student_overview = self._resolve_student_overview(text)
        if student_overview:
            return student_overview, {
                "provider": "YUGMA:student-trained",
                "params": self.model.parameter_count(),
                "entropy": entropy,
                "loss": self.last_loss,
            }

        state_answer = self._resolve_states_query(text)
        if state_answer:
            if effort == "Max Effort" and neural_sample:
                state_answer += f"\n\nYUGMA continuation probe (entropy {entropy}): `{neural_sample}`"
            return state_answer, {
                "provider": "YUGMA:states-trained",
                "params": self.model.parameter_count(),
                "entropy": entropy,
                "loss": self.last_loss,
            }

        matches = self._retrieve_knowledge(text)
        code_snippet = self._compose_code_or_howto(text)

        parts: list[str] = []
        if code_snippet:
            parts.append(code_snippet)

        if matches:
            top_count = 2 if effort == "Max Effort" else 1
            for _, topic, body in matches[:top_count]:
                parts.append(f"**{topic}**: {body}")
        elif not code_snippet:
            question_words = self._tokenize_words(text)
            focus = " ".join(question_words[:6]) if question_words else text
            context_note = f' Continuing from "{prior_user_msgs[-1][:50]}",' if prior_user_msgs else ""
            memory_note = f" Keeping your saved note in mind ({memories[-1]})." if memories else ""
            if text.endswith("?") or lower.startswith(("how ", "why ", "what ", "when ", "explain ", "describe ")):
                parts.append(
                    f"Regarding **{focus}**:{context_note}{memory_note} "
                    f"YUGMA ran this through its PyTorch Transformer ({self.model.parameter_count():,} params, token entropy {entropy}), "
                    f'and doesn\'t yet have a dedicated local entry for "{focus}". '
                    f"Teach YUGMA directly with `learn: <fact about {focus}>` and it will train on it immediately."
                )
            else:
                parts.append(
                    f'YUGMA processed "{text}"{context_note}{memory_note} '
                    f"({self.config.num_layers} layers, {self.config.num_heads} heads, entropy {entropy}). "
                    f"Next-token continuation sample: `{neural_sample or '...'}`\n\n"
                    "Tip: Ask about `student topics`, Physics/Math/CS/Biology concepts, Indian/US states, `learn: <fact>`, `remember <fact>`, or `model status`."
                )

        if effort == "Max Effort" and matches and neural_sample:
            parts.append(f"YUGMA continuation probe (entropy {entropy}): `{neural_sample}`")

        return "\n\n".join(parts), {
            "provider": "YUGMA:pytorch-transformer",
            "params": self.model.parameter_count(),
            "entropy": entropy,
            "loss": self.last_loss,
        }
