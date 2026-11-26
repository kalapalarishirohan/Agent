from .models import AIResponse


class ResponseProcessor:

    def process(self, content: str, tool_used=None) -> AIResponse:
        return AIResponse(
            content=content,
            tool_used=tool_used
        )