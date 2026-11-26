from dataclasses import dataclass, field
from typing import Any


@dataclass
class Message:
    role: str
    content: str


@dataclass
class AIRequest:
    user_id: str
    conversation_id: str
    message: str
    history: list[Message] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AIResponse:
    content: str
    tool_used: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)