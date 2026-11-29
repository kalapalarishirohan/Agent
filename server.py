from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from typing import Any

from core.engine import AIEngine
from core.models import AIRequest, Message

engine = AIEngine()


class ChatHandler(BaseHTTPRequestHandler):

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self._send_json(204, {})

    def do_GET(self) -> None:
        if self.path.rstrip("/") == "/api/health":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "model": "YUGMA",
                    "engine": "YUGMA:pytorch-transformer",
                    "params": engine.neural_engine.model.parameter_count(),
                    "training_steps": engine.neural_engine.training_steps,
                    "loss": engine.neural_engine.last_loss,
                },
            )
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        if self.path.rstrip("/") != "/api/chat":
            self._send_json(404, {"error": "Not found"})
            return

        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0 or length > 1_000_000:
            self._send_json(400, {"error": "Invalid request body"})
            return

        try:
            raw = self.rfile.read(length).decode("utf-8")
            data = json.loads(raw)
        except Exception:
            self._send_json(400, {"error": "Malformed JSON"})
            return

        message = str(data.get("message") or "").strip()
        attachments = data.get("attachments") or []
        if not message and not attachments:
            self._send_json(400, {"error": "Message cannot be empty"})
            return

        if not message and attachments:
            message = f"User attached {len(attachments)} image(s): {', '.join(str(a) for a in attachments)}"

        raw_history = data.get("history") or []
        history: list[Message] = []
        for item in raw_history:
            if isinstance(item, dict) and item.get("role") and item.get("content"):
                history.append(Message(role=str(item["role"]), content=str(item["content"])))

        request = AIRequest(
            user_id=str(data.get("user_id") or "user_001"),
            conversation_id=str(data.get("conversation_id") or "conversation_001"),
            message=message,
            history=history,
            metadata={
                "model": data.get("model"),
                "effort": data.get("effort"),
                "attachments": attachments,
            },
        )

        response = engine.process(request)
        self._send_json(
            200,
            {
                "content": response.content,
                "tool_used": response.tool_used,
                "metadata": response.metadata,
            },
        )

    def log_message(self, format: str, *args: Any) -> None:
        return


def main() -> None:
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    server = ThreadingHTTPServer((host, port), ChatHandler)
    print(f"YUGMA local engine server listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
