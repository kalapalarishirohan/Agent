import unittest
import torch

from core.engine import AIEngine
from core.models import AIRequest, Message
from model.attention import CausalSelfAttention
from model.config import ModelConfig
from model.generate import LocalNeuralEngine, generate_tokens
from model.model import YUGMA
from model.states_data import INDIAN_STATES, INDIAN_UNION_TERRITORIES, US_STATES
from model.students_data import STUDENT_TOPICS
from model.transformer import TransformerBlock


class TestYUGMAModelFromScratch(unittest.TestCase):

    def test_datasets_completeness(self):
        self.assertEqual(len(INDIAN_STATES), 28)
        self.assertEqual(len(INDIAN_UNION_TERRITORIES), 8)
        self.assertEqual(len(US_STATES), 50)
        self.assertGreaterEqual(len(STUDENT_TOPICS), 20)

    def test_attention_and_transformer_shapes(self):
        cfg = ModelConfig(vocab_size=32, block_size=16, embedding_dim=24, num_heads=4, num_layers=2)
        attn = CausalSelfAttention(cfg)
        block = TransformerBlock(cfg)
        x = torch.randn(2, 10, 24)
        self.assertEqual(attn(x).shape, (2, 10, 24))
        self.assertEqual(block(x).shape, (2, 10, 24))

    def test_yugma_forward_loss_and_generation(self):
        cfg = ModelConfig(vocab_size=32, block_size=16, embedding_dim=24, num_heads=4, num_layers=2)
        model = YUGMA(cfg)
        self.assertEqual(model.config.model_name, "YUGMA")
        inputs = torch.randint(0, 32, (1, 8))
        targets = torch.randint(0, 32, (1, 8))
        logits, loss = model(inputs, targets)
        self.assertEqual(logits.shape, (1, 8, 32))
        self.assertIsNotNone(loss)

        generated = generate_tokens(model, inputs, max_new_tokens=6)
        self.assertEqual(generated.shape, (1, 14))

    def test_yugma_neural_engine_students_and_states(self):
        neural = LocalNeuralEngine()
        self.assertEqual(neural.MODEL_NAME, "YUGMA")
        self.assertGreater(neural.training_steps, 0)

        # Student topics: study methods, math, CS, interviews
        study, meta = neural.generate_reply(
            "How should students use active recall and spaced repetition?",
            context=[{"role": "user", "content": "How should students use active recall and spaced repetition?"}],
            memories=[],
        )
        self.assertIn("active recall", study.lower())
        self.assertEqual(meta["provider"], "YUGMA:pytorch-transformer")

        quad, _ = neural.generate_reply(
            "Explain the quadratic formula",
            context=[{"role": "user", "content": "Explain the quadratic formula"}],
            memories=[],
        )
        self.assertIn("discriminant", quad.lower())

        dsa, _ = neural.generate_reply(
            "What is Big O complexity in DSA?",
            context=[{"role": "user", "content": "What is Big O complexity in DSA?"}],
            memories=[],
        )
        self.assertIn("O(log n)", dsa)

        overview, _ = neural.generate_reply(
            "List all student topics",
            context=[{"role": "user", "content": "List all student topics"}],
            memories=[],
        )
        self.assertIn("YUGMA Student Knowledge Coverage", overview)

        # States coverage
        telangana, state_meta = neural.generate_reply(
            "What is the capital of Telangana?",
            context=[{"role": "user", "content": "What is the capital of Telangana?"}],
            memories=[],
        )
        self.assertIn("Hyderabad", telangana)
        self.assertEqual(state_meta["provider"], "YUGMA:states-trained")

        # Incremental learning
        before_steps = neural.training_steps
        stats = neural.train_on_text("Apollo 11 landed on the Moon in 1969", steps=5)
        self.assertEqual(neural.training_steps, before_steps + 5)
        self.assertGreater(stats["params"], 0)

    def test_ai_engine_yugma_routing(self):
        engine = AIEngine()

        calc = engine.process(AIRequest("u1", "c1", "calculate 6 * 7"))
        self.assertEqual(calc.content, "The result is 42")
        self.assertEqual(calc.tool_used, "calculator")

        mem_save = engine.process(AIRequest("u1", "c1", "remember my name is Rishi"))
        self.assertEqual(mem_save.tool_used, "memory")

        mem_get = engine.process(AIRequest("u1", "c1", "what do you know about me"))
        self.assertIn("Rishi", mem_get.content)

        who = engine.process(
            AIRequest(
                "u1",
                "c1",
                "who are you?",
                history=[Message(role="user", content="hi")],
            )
        )
        self.assertIn("YUGMA", who.content)
        self.assertEqual(who.metadata.get("model"), "YUGMA")


if __name__ == "__main__":
    unittest.main()
