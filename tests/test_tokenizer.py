from model.tokenizer import CharacterTokenizer


text = "hello world"

tokenizer = CharacterTokenizer(text)

encoded = tokenizer.encode("hello")
decoded = tokenizer.decode(encoded)

print("Vocabulary:", tokenizer.characters)
print("Encoded:", encoded)
print("Decoded:", decoded)
print("Vocabulary size:", tokenizer.vocab_size)