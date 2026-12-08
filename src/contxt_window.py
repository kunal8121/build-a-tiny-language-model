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
