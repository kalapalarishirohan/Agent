"""Persistent stdio bridge between the Rust `yugma` terminal CLI and the PyTorch YUGMA engine."""

import json
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core.engine import AIEngine
from core.models import AIRequest, Message


def _escape_field(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace("\t", "\\t")
        .replace("\r", "\\r")
        .replace("\n", "\\n")
    )


def main() -> None:
    engine = AIEngine()
    neural = engine.neural_engine
    params = neural.model.parameter_count()
    steps = neural.training_steps
    loss = neural.last_loss if neural.last_loss is not None else 0.0

    # Signal readiness to the Rust CLI host
    sys.stdout.write(f"READY\t{params}\t{steps}\t{loss}\n")
    sys.stdout.flush()

    history: list[Message] = []

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except Exception as exc:
            sys.stdout.write(f"ERR\t{_escape_field(f'Invalid request: {exc}')}\n")
            sys.stdout.flush()
            continue

        cmd = payload.get("cmd", "chat")
        if cmd == "clear":
            history.clear()
            engine.memory_manager.memories.clear()
            sys.stdout.write("CLEARED\n")
            sys.stdout.flush()
            continue

        if cmd == "exit":
            break

        message = str(payload.get("message") or "").strip()
        if not message:
            sys.stdout.write("ERR\tEmpty message\n")
            sys.stdout.flush()
            continue

        request = AIRequest(
            user_id="terminal_user",
            conversation_id="terminal_session",
            message=message,
            history=list(history),
            metadata={"model": "YUGMA", "effort": str(payload.get("effort") or "Medium")},
        )
        response = engine.process(request)

        history.append(Message(role="user", content=message))
        history.append(Message(role="assistant", content=response.content))

        intent = str(response.metadata.get("intent") or "conversation")
        provider = str(response.metadata.get("provider") or "YUGMA")
        tool_used = str(response.tool_used or "")
        resp_params = str(response.metadata.get("params") or neural.model.parameter_count())

        sys.stdout.write(
            "\t".join(
                [
                    "REPLY",
                    _escape_field(intent),
                    _escape_field(provider),
                    _escape_field(tool_used),
                    _escape_field(resp_params),
                    _escape_field(response.content),
                ]
            )
            + "\n"
        )
        sys.stdout.flush()


if __name__ == "__main__":
    main()
