class CharacterTokenizer:

    def __init__(self, text: str):

        self.characters = sorted(set(text))

        self.stoi = {
            character: index
            for index, character in enumerate(self.characters)
        }

        self.itos = {
            index: character
            for character, index in self.stoi.items()
        }

        self.vocab_size = len(self.characters)

    def encode(self, text: str) -> list[int]:

        return [
            self.stoi[character]
            for character in text
        ]

    def decode(self, tokens: list[int]) -> str:

        return "".join(
            self.itos[token]
            for token in tokens
        )