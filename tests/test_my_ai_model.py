import unittest
import torch

from core.engine import AIEngine
from core.models import AIRequest, Message
from model.attention import CausalSelfAttention
from model.config import ModelConfig
from model.generate import LocalNeuralEngine, generate_tokens
from model.model import MyAIModel
from model.states_data import INDIAN_STATES, INDIAN_UNION_TERRITORIES, US_STATES
from model.transformer import TransformerBlock


class TestMyAIModelFromScratch(unittest.TestCase):

    def test_states_dataset_completeness(self):
        self.assertEqual(len(INDIAN_STATES), 28)
        self.assertEqual(len(INDIAN_UNION_TERRITORIES), 8)
        self.assertEqual(len(US_STATES), 50)

    def test_attention_and_transformer_shapes(self):
        cfg = ModelConfig(vocab_size=32, block_size=16, embedding_dim=24, num_heads=4, num_layers=2)
        attn = CausalSelfAttention(cfg)
        block = TransformerBlock(cfg)
        x = torch.randn(2, 10, 24)
        self.assertEqual(attn(x).shape, (2, 10, 24))
        self.assertEqual(block(x).shape, (2, 10, 24))

    def test_model_forward_loss_and_generation(self):
        cfg = ModelConfig(vocab_size=32, block_size=16, embedding_dim=24, num_heads=4, num_layers=2)
        model = MyAIModel(cfg)
        inputs = torch.randint(0, 32, (1, 8))
        targets = torch.randint(0, 32, (1, 8))
        logits, loss = model(inputs, targets)
        self.assertEqual(logits.shape, (1, 8, 32))
        self.assertIsNotNone(loss)

        generated = generate_tokens(model, inputs, max_new_tokens=6)
        self.assertEqual(generated.shape, (1, 14))

    def test_local_neural_engine_states_and_training(self):
        neural = LocalNeuralEngine()
        self.assertGreater(neural.training_steps, 0)

        # Indian state capital
        telangana, meta = neural.generate_reply(
            "What is the capital of Telangana?",
            context=[{"role": "user", "content": "What is the capital of Telangana?"}],
            memories=[],
        )
        self.assertIn("Hyderabad", telangana)
        self.assertEqual(meta["provider"], "my-ai:states-trained")

        # US state capital & reverse lookup
        texas, _ = neural.generate_reply(
            "What is the capital of Texas?",
            context=[{"role": "user", "content": "What is the capital of Texas?"}],
            memories=[],
        )
        self.assertIn("Austin", texas)

        reverse_cap, _ = neural.generate_reply(
            "Which state has capital Sacramento?",
            context=[{"role": "user", "content": "Which state has capital Sacramento?"}],
            memories=[],
        )
        self.assertIn("California", reverse_cap)

        # States of matter
        matter, _ = neural.generate_reply(
            "What are the states of matter?",
            context=[{"role": "user", "content": "What are the states of matter?"}],
            memories=[],
        )
        self.assertIn("Plasma", matter)

        # Incremental local training
        before_steps = neural.training_steps
        stats = neural.train_on_text("Apollo 11 landed on the Moon in 1969", steps=5)
        self.assertEqual(neural.training_steps, before_steps + 5)
        self.assertGreater(stats["params"], 0)

    def test_ai_engine_dynamic_routing_and_states(self):
        engine = AIEngine()

        calc = engine.process(AIRequest("u1", "c1", "calculate 6 * 7"))
        self.assertEqual(calc.content, "The result is 42")
        self.assertEqual(calc.tool_used, "calculator")

        mem_save = engine.process(AIRequest("u1", "c1", "remember my name is Rishi"))
        self.assertEqual(mem_save.tool_used, "memory")

        mem_get = engine.process(AIRequest("u1", "c1", "what do you know about me"))
        self.assertIn("Rishi", mem_get.content)

        south_india = engine.process(AIRequest("u1", "c1", "list states in South India"))
        self.assertIn("Karnataka", south_india.content)
        self.assertIn("Telangana", south_india.content)

        attn_answer = engine.process(
            AIRequest(
                "u1",
                "c1",
                "explain self-attention",
                history=[Message(role="user", content="hello")],
            )
        )
        self.assertIn("attention", attn_answer.content.lower())
        self.assertGreater(attn_answer.metadata.get("params", 0), 0)


if __name__ == "__main__":
    unittest.main()
