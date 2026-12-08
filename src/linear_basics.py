
import torch
import torch.nn as nn

# Step 1: Vocabulary
chars = ['e', 'h', 'l', 'o']

vocab_size = len(chars)
embedding_dim = 3

# Step 2: Embedding layer
embedding = nn.Embedding(vocab_size, embedding_dim)

# Step 3: Input character IDs
x = torch.tensor([1, 0, 2, 2])

# Step 4: Convert IDs into vectors
embeddings = embedding(x)

print("Embedding shape:", embeddings.shape)

# Step 5: Create Linear layer
linear = nn.Linear(embedding_dim, vocab_size)

# Step 6: Pass embeddings through Linear layer
logits = linear(embeddings)

print("Logits:")
print(logits)

print("Logits shape:", logits.shape)


# Convert logits into probabilities

probabilities = torch.softmax(logits, dim=-1)

print("Probabilities:")
print(probabilities)

print("Probability sums:")
print(probabilities.sum(dim=-1))

predicted_ids = torch.argmax(probabilities, dim=-1)

print("Predicted IDs:")
print(predicted_ids)

itos = {
    0: 'e',
    1: 'h',
    2: 'l',
    3: 'o'
}

for idx in predicted_ids:
    print(itos[idx.item()])

# Actual target characters
y = torch.tensor([0, 2, 2, 3])

# Create loss function
loss_fn = nn.CrossEntropyLoss()

# Calculate loss
loss = loss_fn(logits, y)

print("Cross Entropy Loss:")
print(loss)




# Calculate gradients
loss.backward()

print("Embedding gradients:")
print(embedding.weight.grad)

print("Linear gradients:")
print(linear.weight.grad)

print("Linear bias gradients:")
print(linear.bias.grad)


#Create Optimizer
optimizer = torch.optim.SGD(
    list(embedding.parameters()) + list(linear.parameters()),
    lr = 0.1
)

# Update weights
optimizer.step()


for step in range(500):

    optimizer.zero_grad()

    # Forward pass
    embeddings = embedding(x)
    logits = linear(embeddings)

    # Calculate loss
    loss = loss_fn(logits, y)

    # Backward pass
    loss.backward()

    # Update weights
    optimizer.step()

    if step % 100 == 0:
        print(step, loss.item())



start_char = "h"

stoi = {
    'e': 0,
    'h': 1,
    'l': 2,
    'o': 3
}

input_id = stoi[start_char]

input_tensor = torch.tensor([input_id])

print(input_tensor)

generated_text = start_char

with torch.no_grad():

    for step in range(10):
        # 1. Convert input ID into embedding
        embeddings = embedding(input_tensor)

        # 2. Generate logits
        logits = linear(embeddings)

        # 3. Convert logits into probabilities
        probabilities = torch.softmax(logits, dim=-1)

        # 4. Select the most probable character ID
        predicted_id = torch.argmax(probabilities, dim=-1)

        # 5. Convert ID into character
        predicted_char = itos[predicted_id.item()]

        # 6. Add predicted character to generated text
        generated_text += predicted_char

        # 7. Make predicted ID the next input
        input_tensor = predicted_id

    print("Generated text:", generated_text)




