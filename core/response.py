from typing import Any

from .models import AIResponse


class ResponseProcessor:

    def process(
        self,
        content: str,
        tool_used: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AIResponse:
        return AIResponse(
            content=content,
            tool_used=tool_used,
            metadata=metadata or {},
        )
