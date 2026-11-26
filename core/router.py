class IntentRouter:

    def classify(self, message: str) -> str:

        text = message.lower().strip()

        if any(word in text for word in [
            "calculate",
            "multiply",
            "divide",
            "plus",
            "minus",
            "add",
            "subtract"
        ]):
            return "calculator"

        if any(word in text for word in [
            "search",
            "latest",
            "today",
            "news"
        ]):
            return "web_search"

        if any(word in text for word in [
            "remember",
            "do you know me",
            "what do you know about me"
        ]):
            return "memory"

        return "conversation"