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


#train model

for step in range(501):

    optimizer.zero_grad()

    embeddings = embedding(X)

    logits = linear(embeddings)

    loss = loss_fn(logits.transpose(1,2), Y)

    loss.backward()

    optimizer.step()

    if step % 50 == 0:
        print("Step:", step, "Loss:", loss.item())



# Check Model Prediction

with torch.no_grad():

    embeddings = embedding(X)

    logits = linear(embeddings)

    predictions = torch.argmax(logits, dim=-1)

print("Actual targets:")
print(Y)

print("Predictions:")
print(predictions)