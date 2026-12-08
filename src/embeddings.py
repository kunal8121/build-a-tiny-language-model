import torch
import torch.nn as nn

chars = ['e', 'h', 'l', 'o']

voca_size = len(chars)

# Embedding dimension
embedding_dim = 3

# Create embedding layer
embedding = nn.Embedding(voca_size, embedding_dim)

# Input character IDs
x = torch.tensor([1, 0, 2, 2])

# Convert IDs into embedding vectors
output = embedding(x)

print("Input:", x)
print("Embedding output:")
print(output)
print("Output shape:", output.shape)


print("Requires grad:", output.requires_grad)
print("Grad function:", output.grad_fn)

# Calculate a simple loss
loss = output.sum()

# Backpropagation
loss.backward()

# Check embedding gradients
print("Embedding gradients:")
print(embedding.weight.grad)



