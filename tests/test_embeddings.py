import torch

from model.tokenizer import CharacterTokenizer
from model.embeddings import TokenEmbedding


text = "hello world"

tokenizer = CharacterTokenizer(text)

tokens = tokenizer.encode("hello")

token_ids = torch.tensor(tokens)

embedding_dim = 16

embedding = TokenEmbedding(
    tokenizer.vocab_size,
    embedding_dim
)

output = embedding(token_ids)

print("Token IDs:")
print(token_ids)

print("\nEmbedding shape:")
print(output.shape)

print("\nEmbeddings:")
print(output)