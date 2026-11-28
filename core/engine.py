from datetime import datetime
import re

from model.generate import LocalNeuralEngine

from .context import ContextManager
from .memory import MemoryManager
from .models import AIRequest, AIResponse
from .orchestrator import Orchestrator
from .response import ResponseProcessor
from .router import IntentRouter

from tools.calculator import calculator
from tools.registry import ToolRegistry


class AIEngine:

    def __init__(self):
        self.context_manager = ContextManager()
        self.memory_manager = MemoryManager()
        self.orchestrator = Orchestrator()
        self.response_processor = ResponseProcessor()

        self.tools = ToolRegistry()
        self.tools.register("calculator", calculator)

        self.intent_router = IntentRouter()
        self.neural_engine = LocalNeuralEngine()

    def process(self, request: AIRequest) -> AIResponse:
        context = self.context_manager.build_context(request)
        intent = self.intent_router.classify(request.message)
        memories = self.memory_manager.get_memories(request.user_id)
        decision = self.orchestrator.decide(intent)

        requested_model = request.metadata.get("model")
        effort = request.metadata.get("effort")
        if requested_model == "my-ai Fast" and not effort:
            effort = "Low"
        elif requested_model == "my-ai Deep":
            effort = "Max Effort"

        # 1. Calculator tool
        if decision["action"] == "tool" and decision["tool"] == "calculator":
            expression = self._extract_expression(request.message)
            if expression:
                try:
                    result = self.tools.execute("calculator", expression=expression)
                    return self.response_processor.process(
                        f"The result is {result}",
                        tool_used="calculator",
                        metadata={
                            "intent": intent,
                            "provider": "tool:calculator",
                            "expression": expression,
                        },
                    )
                except Exception:
                    pass

        # 2. Memory management
        if decision["action"] == "memory":
            reply = self._handle_memory(request.user_id, request.message, memories)
            return self.response_processor.process(
                reply,
                tool_used="memory",
                metadata={"intent": intent, "provider": "core:memory"},
            )

        # 3. Local clock / date queries
        if decision["action"] == "tool" and decision["tool"] == "web_search":
            lower = request.message.lower()
            if any(k in lower for k in ("time", "date", "today", "day is it")):
                now = datetime.now()
                return self.response_processor.process(
                    f"It is currently {now.strftime('%A, %B %d, %Y at %I:%M %p')}.",
                    tool_used="clock",
                    metadata={"intent": intent, "provider": "core:clock"},
                )

        # 4. Self-contained from-scratch PyTorch Transformer + local retrieval engine
        reply, neural_meta = self.neural_engine.generate_reply(
            message=request.message,
            context=context,
            memories=memories,
            effort=effort,
        )
        return self.response_processor.process(
            reply,
            metadata={
                "intent": intent,
                "model": requested_model or "my-ai Transformer",
                "effort": effort or "Medium",
                **neural_meta,
            },
        )

    def _extract_expression(self, message: str) -> str:
        text = message.lower().strip().rstrip("?=")

        text = re.sub(r"\bdivided\s+by\b", "/", text)
        text = re.sub(r"\bmultiplied\s+by\b", "*", text)
        text = re.sub(r"\btimes\b", "*", text)
        text = re.sub(r"\bplus\b", "+", text)
        text = re.sub(r"\bminus\b", "-", text)
        text = re.sub(r"\bover\b", "/", text)
        text = text.replace("^", "**")

        add_match = re.search(
            r"\badd\s+(-?\d+(?:\.\d+)?)\s+(?:and|to)\s+(-?\d+(?:\.\d+)?)", text
        )
        if add_match:
            return f"{add_match.group(1)} + {add_match.group(2)}"

        mul_match = re.search(
            r"\bmultiply\s+(-?\d+(?:\.\d+)?)\s+(?:and|by)\s+(-?\d+(?:\.\d+)?)", text
        )
        if mul_match:
            return f"{mul_match.group(1)} * {mul_match.group(2)}"

        div_match = re.search(
            r"\bdivide\s+(-?\d+(?:\.\d+)?)\s+by\s+(-?\d+(?:\.\d+)?)", text
        )
        if div_match:
            return f"{div_match.group(1)} / {div_match.group(2)}"

        sub_match = re.search(
            r"\bsubtract\s+(-?\d+(?:\.\d+)?)\s+from\s+(-?\d+(?:\.\d+)?)", text
        )
        if sub_match:
            return f"{sub_match.group(2)} - {sub_match.group(1)}"

        for word in ("calculate", "what is", "whats", "what's", "solve", "evaluate", "compute"):
            text = text.replace(word, " ")

        candidate = re.sub(r"[^0-9+\-*/().%\s]", "", text).strip()
        if re.search(r"\d", candidate) and re.search(r"[+\-*/%]", candidate):
            return candidate
        return ""

    def _handle_memory(self, user_id: str, message: str, memories: list[str]) -> str:
        text = message.strip()
        lower = text.lower()

        if any(q in lower for q in ("do you know", "what do you know", "what is my name", "what did i")):
            if not memories:
                return (
                    "I don't have anything saved about you yet. "
                    "Tell me something with `remember ...` and I'll keep it in session memory."
                )
            bullet_list = "\n".join(f"- {item}" for item in memories)
            return f"Here is what I remember from this session:\n{bullet_list}"

        if "forget" in lower:
            self.memory_manager.memories[user_id] = []
            return "Cleared your saved session memories."

        fact = re.sub(
            r"^(?:please\s+)?remember\s+(?:that\s+)?", "", text, flags=re.IGNORECASE
        ).strip()
        name_match = re.match(r"^(?:my name is|call me)\s+(.+)$", text, flags=re.IGNORECASE)
        if name_match:
            fact = f"Your name is {name_match.group(1).strip()}"

        if not fact:
            return "What would you like me to remember?"

        self.memory_manager.save_memory(user_id, fact)
        return f'Got it — I\'ll remember: "{fact}".'
