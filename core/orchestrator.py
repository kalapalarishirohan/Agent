class Orchestrator:

    def decide(self, intent: str) -> dict:

        if intent == "calculator":
            return {
                "action": "tool",
                "tool": "calculator"
            }

        if intent == "web_search":
            return {
                "action": "tool",
                "tool": "web_search"
            }

        if intent == "memory":
            return {
                "action": "memory"
            }

        return {
            "action": "model"
        }