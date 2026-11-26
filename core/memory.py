class MemoryManager:

    def __init__(self):
        self.memories: dict[str, list[str]] = {}

    def get_memories(self, user_id: str) -> list[str]:
        return self.memories.get(user_id, [])

    def save_memory(self, user_id: str, memory: str):
        self.memories.setdefault(user_id, []).append(memory)