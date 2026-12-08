# text1 = """
# hello world
# hello there
# how are you
# hello friend
# how is life
# """
#
#
# chars =  sorted(list(set(text1)))
#
# vocab_size = len(chars)
#
# stoi = {ch: i for i, ch in enumerate(chars)}
#
# itos = {i: ch for i, ch in enumerate(chars)}
#
# encoded_text = [stoi[ch] for ch in text1]
#
# print("Vocabulary:", chars)
# print("Vocabulary size:", vocab_size)
# print("Character to ID:", stoi)
# print("Encoded text:", encoded_text)
#
# decoded_text = "".join([itos[i] for i in encoded_text])
#
# print("Decoded text:")
# print(decoded_text)
#
#
# text2 = "hello"
#
# # Input: all characters except the last one
# inputs = text2[:-1]
#
# # Target: all characters except the first one
# targets = text2[1:]
#
# print("Input:", inputs)
# print("Target:", targets)
#
# # Display input-target pairs
# for i in range(len(inputs)):
#     print(inputs[i], " -> ", targets[i])


import torch

text = "hello"

# Step 1: Unique characters
chars = sorted(list(set(text)))

# Step 2: Create mappings
stoi = {}
itos = {}

for i, ch in enumerate(chars):
    stoi[ch] = i
    itos[i] = ch

print("Vocabulary:", chars)
print("stoi:", stoi)
print("itos:", itos)

# Step 3: Input and target
inputs = text[:-1]
targets = text[1:]

# Step 4: Encode
encoded_inputs = []
encoded_targets = []

for ch in inputs:
    encoded_inputs.append(stoi[ch])

for ch in targets:
    encoded_targets.append(stoi[ch])

# Step 5: Convert to tensors
x = torch.tensor(encoded_inputs)
y = torch.tensor(encoded_targets)

print("Input tensor:", x)
print("Target tensor:", y)



