from .models import AIRequest, AIResponse
from .context import ContextManager
from .memory import MemoryManager
from .orchestrator import Orchestrator
from .response import ResponseProcessor
from .router import IntentRouter

from tools.registry import ToolRegistry
from tools.calculator import calculator


class AIEngine:

    def __init__(self):

        self.context_manager = ContextManager()
        self.memory_manager = MemoryManager()
        self.orchestrator = Orchestrator()
        self.response_processor = ResponseProcessor()

        self.tools = ToolRegistry()
        self.tools.register("calculator", calculator)

        self.intent_router = IntentRouter()

    def process(self, request: AIRequest) -> AIResponse:

        # 1. Build context
        context = self.context_manager.build_context(request)

        # 2. Classify intent
        intent = self.intent_router.classify(
            request.message
        )

        print(f"[Router] Intent: {intent}")

        # 3. Load memory
        memories = self.memory_manager.get_memories(
            request.user_id
        )

        # 4. Decide what to do
        decision = self.orchestrator.decide(
            intent
        )

        # 5. Execute tool if necessary
        if decision["action"] == "tool":

            if decision["tool"] == "calculator":

                expression = self._extract_expression(
                    request.message
                )

                result = self.tools.execute(
                    "calculator",
                    expression=expression
                )

                response = f"The result is {result}"

                return self.response_processor.process(
                    response,
                    tool_used="calculator"
                )

        # 6. Temporary model response
        response = (
            "The model layer is not connected yet. "
            "Your request was successfully processed "
            "by the AI engine."
        )

        return self.response_processor.process(response)

    def _extract_expression(self, message: str) -> str:

        expression = message

        replacements = [
            "calculate",
            "what is",
            "multiply",
            "divide"
        ]

        for word in replacements:
            expression = expression.lower().replace(
                word,
                ""
            )

        return expression.strip()