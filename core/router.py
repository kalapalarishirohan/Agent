import re


class IntentRouter:

    _MATH_EXPR_RE = re.compile(r"^\s*[-+]?\d+(?:\.\d+)?(?:\s*[-+*/%^()]+\s*[-+]?\d+(?:\.\d+)?|\s*[()])+\s*\??\s*$")

    def classify(self, message: str) -> str:
        text = message.lower().strip()

        if self._MATH_EXPR_RE.match(text) or any(
            word in text
            for word in [
                "calculate",
                "multiply",
                "divide",
                "plus",
                "minus",
                "add",
                "subtract",
                "what is ",
                "solve ",
            ]
        ) and re.search(r"\d", text):
            return "calculator"

        if any(
            phrase in text
            for phrase in [
                "remember",
                "my name is",
                "call me ",
                "do you know me",
                "what do you know about me",
                "what is my name",
                "forget",
            ]
        ):
            return "memory"

        if any(
            word in text
            for word in [
                "search",
                "latest",
                "today",
                "news",
                "current time",
                "what time",
                "what date",
                "day is it",
            ]
        ):
            return "web_search"

        return "conversation"
