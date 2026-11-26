from .models import AIRequest


class ContextManager:

    def build_context(self, request: AIRequest) -> list[dict]:
        context = []

        for message in request.history:
            context.append({
                "role": message.role,
                "content": message.content
            })

        context.append({
            "role": "user",
            "content": request.message
        })

        return context