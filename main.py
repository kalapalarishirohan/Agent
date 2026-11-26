from core.engine import AIEngine
from core.models import AIRequest


def main():

    ai = AIEngine()

    while True:

        user_input = input("\nYou: ")

        if user_input.lower() in ["exit", "quit"]:
            break

        request = AIRequest(
            user_id="user_001",
            conversation_id="conversation_001",
            message=user_input
        )

        response = ai.process(request)

        print("AI:", response.content)


if __name__ == "__main__":
    main()