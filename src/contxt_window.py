import torch

text = "hello"

chars = sorted(list(set(text)))

stoi = {}
itos = {}

for i, ch in enumerate(chars):
    stoi[ch] = i
    itos[i] = ch

data = []

for ch in text:
    data.append(stoi[ch])

print("Encoded data:", data)

block_size = 3

X = []
Y = []

for i in range(len(data) - block_size):

    chunk = data[i:i + block_size + 1]

    x = chunk[:-1]
    y = chunk[1:]

    X.append(x)
    Y.append(y)

X = torch.tensor(X)
Y = torch.tensor(Y)

print("X:", X)
print("Y:", Y)

print("X shape:", X.shape)
print("Y shape:", Y.shape)


for row in X:

    for i in range(len(row)):

        input_context = row[:i+1]

        target = row[i+1] if i + 1 < len(row) else None

        print("Input:", input_context.tolist(), "Target:", target)



import torch.nn as nn

vocab_size = len(chars)
embedding_dim = 4

embedding = nn.Embedding(vocab_size, embedding_dim)

embeddings = embedding(X)

print("Embedding table:")
print(embedding.weight)

print("Input shape:", X.shape)
print("Embedding shape:", embeddings.shape)


linear = nn.Linear(embedding_dim, vocab_size)

logits = linear(embeddings)

print("Embeddings shape:", embeddings.shape)
print("Logits shape:", logits.shape)
print("Logits:", logits)


probabilities = torch.softmax(logits, dim=-1)

predictions = torch.argmax(probabilities, dim=-1)

print("Probabilities:", probabilities)
print("Predictions:", predictions)

loss_fn = nn.CrossEntropyLoss()

loss = loss_fn(logits.transpose(1,2), Y)

print("Loss:", loss.item())



#Create optimizer

optimizer =  torch.optim.Adam(
    list(embedding.parameters()) + list(linear.parameters()),
    lr = 0.1)

optimizer.zero_grad()

loss.backward()

print("Embedding gradients:")
print(embedding.weight.grad)

print("Linear Gradient:")
print(linear.weight.grad)



# Save old weights
old_weight = embedding.weight.clone()

# Update weights
optimizer.step()

# Compare
print("Old embedding weights:")
print(old_weight)

print("New embedding weights:")
print(embedding.weight)



# Train the model for 501 iterations (steps 0 to 500)
for step in range(501):

    # Clear gradients from the previous iteration.
    # PyTorch accumulates gradients by default, so we must reset them
    # before calculating gradients for the current iteration.
    optimizer.zero_grad()

    # Convert input token IDs into their corresponding embedding vectors.
    # Shape: [Batch, Sequence Length] -> [Batch, Sequence Length, Embedding Dimension]
    embeddings = embedding(X)

    # Pass each token's embedding through the Linear layer.
    # This produces raw scores (logits) for every character in the vocabulary.
    # Shape: [Batch, Sequence Length, Embedding Dimension]
    #      -> [Batch, Sequence Length, Vocabulary Size]
    logits = linear(embeddings)

    # Calculate prediction error using CrossEntropyLoss.
    # transpose(1, 2) swaps Sequence Length and Vocabulary dimensions
    # because CrossEntropyLoss expects logits in [Batch, Vocabulary, Sequence Length] format.
    # Y contains the correct next-token IDs for every input position.
    loss = loss_fn(logits.transpose(1, 2), Y)

    # Backpropagation:
    # Calculate gradients of the loss with respect to all trainable parameters.
    # These gradients tell us how each weight should change to reduce the loss.
    loss.backward()

    # Update embedding and Linear layer weights using the calculated gradients.
    # The optimizer uses these gradients and its learning-rate strategy to improve the model.
    optimizer.step()

    # Print the loss after every 50 training steps to monitor learning progress.
    if step % 50 == 0:
        print("Step:", step, "Loss:", loss.item())




# Check Model Prediction

# Disable gradient calculation during inference.
# This saves memory and avoids unnecessary gradient computations.
with torch.no_grad():

    # Convert input token IDs into their corresponding embedding vectors.
    # Shape: [Batch, Sequence Length] -> [Batch, Sequence Length, Embedding Dimension]
    embeddings = embedding(X)

    # Pass embedding vectors through the Linear layer.
    # This generates vocabulary scores (logits) for every position.
    # Shape: [Batch, Sequence Length, Embedding Dimension]
    #      -> [Batch, Sequence Length, Vocabulary Size]
    logits = linear(embeddings)

    # Select the index of the highest-scoring character from the vocabulary.
    # dim=-1 means we select the highest score along the last dimension (vocabulary).
    # Output contains predicted token IDs, not probabilities.
    # Shape: [Batch, Sequence Length, Vocabulary Size]
    #      -> [Batch, Sequence Length]
    predictions = torch.argmax(logits, dim=-1)

print("Actual targets:")
print(Y)

print("Predictions:")
print(predictions)