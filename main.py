from core.engine import AIEngine
from core.models import AIRequest, Message


def main():
    ai = AIEngine()
    history: list[Message] = []

    while True:
        user_input = input("\nYou: ")

        if user_input.lower() in ["exit", "quit"]:
            break

        request = AIRequest(
            user_id="user_001",
            conversation_id="conversation_001",
            message=user_input,
            history=list(history),
        )

        response = ai.process(request)
        print("AI:", response.content)

        history.append(Message(role="user", content=user_input))
        history.append(Message(role="assistant", content=response.content))


if __name__ == "__main__":
    main()
