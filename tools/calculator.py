def calculator(expression: str):
    allowed = set("0123456789+-*/(). ")

    if not set(expression) <= allowed:
        raise ValueError("Invalid mathematical expression")

    return eval(expression, {"__builtins__": {}}, {})