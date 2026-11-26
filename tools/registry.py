class ToolRegistry:

    def __init__(self):
        self.tools = {}

    def register(self, name, function):
        self.tools[name] = function

    def execute(self, name, **kwargs):
        if name not in self.tools:
            raise ValueError(f"Tool '{name}' not found")

        return self.tools[name](**kwargs)