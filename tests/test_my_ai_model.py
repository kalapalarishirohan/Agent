import unittest
import torch

from core.engine import AIEngine
from core.models import AIRequest, Message
from model.attention import CausalSelfAttention
from model.config import ModelConfig
from model.generate import LocalNeuralEngine, generate_tokens
from model.model import MyAIModel
from model.transformer import TransformerBlock


class TestMyAIModelFromScratch(unittest.TestCase):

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

    def test_local_neural_engine_learn_and_retrieve(self):
        neural = LocalNeuralEngine()
        before_steps = neural.training_steps
        stats = neural.train_on_text("Apollo 11 landed on the Moon in 1969", steps=5)
        self.assertEqual(neural.training_steps, before_steps + 5)
        self.assertGreater(stats["params"], 0)

        reply, meta = neural.generate_reply(
            "When did Apollo 11 land on the Moon?",
            context=[{"role": "user", "content": "When did Apollo 11 land on the Moon?"}],
            memories=[],
        )
        self.assertIn("1969", reply)
        self.assertEqual(meta["provider"], "my-ai:pytorch-transformer")

    def test_ai_engine_dynamic_routing(self):
        engine = AIEngine()

        calc = engine.process(AIRequest("u1", "c1", "calculate 6 * 7"))
        self.assertEqual(calc.content, "The result is 42")
        self.assertEqual(calc.tool_used, "calculator")

        mem_save = engine.process(AIRequest("u1", "c1", "remember my name is Rishi"))
        self.assertEqual(mem_save.tool_used, "memory")

        mem_get = engine.process(AIRequest("u1", "c1", "what do you know about me"))
        self.assertIn("Rishi", mem_get.content)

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
