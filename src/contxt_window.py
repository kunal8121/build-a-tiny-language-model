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




# Disable gradient calculations because we are only inspecting predictions.
with torch.no_grad():

    # Convert all input token IDs into embedding vectors.
    # Shape: [2, 3] -> [2, 3, 4]
    embeddings = embedding(X)

    # Generate vocabulary scores for every input position.
    # Shape: [2, 3, 4]
    logits = linear(embeddings)

    # Print the logits for the first sequence's last character (l).
    # X[0, 2] represents the character 'l' in "hel".
    print("Logits for l in 'hel':")
    print(logits[0, 2])

    # Print the logits for the second sequence's middle character (l).
    # X[1, 1] represents the character 'l' in "ell".
    print("Logits for l in 'ell':")
    print(logits[1, 1])

    # Check whether both characters produce exactly the same logits.
    # torch.equal() returns True if both tensors have identical values.
    print("Are logits identical?", torch.equal(logits[0, 2], logits[1, 1]))




# Create Positional Embeddings

# Define the maximum number of token positions in our input sequence.
# Our context window contains 3 characters.
block_size = 3

# Create a positional embedding layer.
# It contains 3 rows (one for each position).
# Each position is represented by a vector of 4 numbers.
position_embedding = nn.Embedding(block_size, embedding_dim)

# Create position IDs: 0, 1, and 2.
# These IDs represent the positions of characters in a sequence.
positions = torch.arange(block_size)

# Convert position IDs into their corresponding embedding vectors.
# Shape: [3] -> [3, 4]
pos_embeddings = position_embedding(positions)

# Print the position IDs.
print("Position IDs:")
print(positions)

# Print the positional embedding vectors.
print("Positional Embeddings:")
print(pos_embeddings)




#Add the embeddings (Token Embedding + positional Embeddings )

# Convert input token IDs into their character embedding vectors.
# Token embeddings represent WHAT each character is.
# However, they do not tell the model WHERE a character appears in the sequence.
# For example, the character 'l' gets the same token embedding
# whether it appears at position 0, 1, or 2.
token_embeddings = embedding(X)


# Get positional embeddings for all positions in the context window.
# Positional embeddings represent WHERE each character appears in the sequence.
# Each position (0, 1, 2) gets its own learnable vector.
# We need them because the model must understand the order of characters.
pos_embeddings = position_embedding(positions)


# Combine token information and positional information by adding their vectors.
# Token embedding tells the model WHAT the character is.
# Positional embedding tells the model WHERE the character is.
# Together, they give the model both character identity and position information.
# Broadcasting automatically applies the same positional vectors to every batch.
# Shape: [2, 3, 4] + [3, 4] -> [2, 3, 4]
combined_embeddings = token_embeddings + pos_embeddings


# Print the original token embeddings.
print("Token Embeddings:")
print(token_embeddings)


# Print the positional embeddings.
print("Positional Embeddings:")
print(pos_embeddings)


# Print the final embeddings containing both token and position information.
print("Combined Embeddings:")
print(combined_embeddings)


# Print the final tensor shape.
print("Combined Shape:", combined_embeddings.shape)

# - Token Embedding: What is the token?
#- Positional Embedding: Where is the token?
#- Combined Embedding: What is the token + Where does it appear?




#How char representation changes when vectors are combined

# Compare the combined representation of 'l' in the first sequence "hel".
# X[0, 2] represents 'l' at position 2 in the first sequence.
print("Combined embedding of l in 'hel':")
print(combined_embeddings[0, 2])


# Compare the combined representation of 'l' in the second sequence "ell".
# X[1, 1] represents 'l' at position 1 in the second sequence.
print("Combined embedding of l in 'ell':")
print(combined_embeddings[1, 1])


# Check whether both combined representations are identical.
# They should be different because the two characters have different positions.
print(
    "Are combined embeddings identical?",
    torch.equal(combined_embeddings[0, 2], combined_embeddings[1, 1])
)



#Learning Query , Key , Value

# Create a Linear layer that transforms each token representation into a Query vector.
# Query represents what information a token is looking for.
# Input dimension = 4, Output dimension = 4.
query_layer = nn.Linear(embedding_dim, embedding_dim, bias=False)

# Create a Linear layer that transforms each token representation into a Key vector.
# Key represents what information a token makes available for matching with Queries.
key_layer = nn.Linear(embedding_dim, embedding_dim, bias=False)

# Create a Linear layer that transforms each token representation into a Value vector.
# Value contains the actual information that can be passed to other tokens.
value_layer = nn.Linear(embedding_dim, embedding_dim, bias=False)


# Transform combined token and positional embeddings into Query vectors.
# Shape: [Batch, Sequence Length, Embedding Dimension] -> [2, 3, 4]
queries = query_layer(combined_embeddings)

# Transform combined embeddings into Key vectors.
# Every token gets its own Key representation.
# Shape: [2, 3, 4] -> [2, 3, 4]
keys = key_layer(combined_embeddings)

# Transform combined embeddings into Value vectors.
# Every token gets its own Value representation.
# Shape: [2, 3, 4] -> [2, 3, 4]
values = value_layer(combined_embeddings)


# Print Query vectors generated for every token.
print("Queries:")
print(queries)

# Print Key vectors generated for every token.
print("Keys:")
print(keys)

# Print Value vectors generated for every token.
print("Values:")
print(values)


# Print the shapes to verify that all three transformations preserve our dimensions.
print("Queries Shape:", queries.shape)
print("Keys Shape:", keys.shape)
print("Values Shape:", values.shape)





#calculate attention scores

# Transpose the last two dimensions of the Keys tensor.
# Original Keys shape: [Batch, Sequence Length, Embedding Dimension]
# [2, 3, 4] -> [2, 4, 3]
# We transpose because matrix multiplication needs the Key dimension
# in the correct position for calculating Query-Key dot products.
keys_transposed = keys.transpose(-2, -1)


# Multiply every Query vector with every Key vector in the same sequence.
# This calculates a dot product between each Query and all Keys.
# Shape: [2, 3, 4] @ [2, 4, 3] -> [2, 3, 3]
attention_scores = queries @ keys_transposed


# Print the raw attention scores for both sequences.
print("Attention Scores:")
print(attention_scores)


# Print the shape of the attention score tensor.
print("Attention Scores Shape:", attention_scores.shape)




#. Next step: Scaling attention scores

# Get the dimension of each Key vector.
# Our Key vectors contain 4 numbers.
head_size = keys.shape[-1]

# Scale attention scores by dividing them by sqrt(head_size).
# This prevents dot product scores from becoming excessively large.
scaled_attention_scores = attention_scores / (head_size ** 0.5)

# Print the scaled scores.
print("Scaled Attention Scores:")
print(scaled_attention_scores)


# Convert scaled scores into probabilities.
# Softmax runs across the last dimension (all Key positions).
attention_weights = torch.softmax(scaled_attention_scores, dim=-1)

# Print the attention probabilities.
print("Attention Weights:")
print(attention_weights)

# Add the probabilities of all Keys for each Query.
# Every row should sum to approximately 1.
print("Sum of Attention Weights:")
print(attention_weights.sum(dim=-1))




# Convert scaled scores into probabilities.
# Softmax runs across the last dimension (all Key positions).
attention_weights = torch.softmax(scaled_attention_scores, dim=-1)

# Print the attention probabilities.
print("Attention Weights:")
print(attention_weights)

# Add the probabilities of all Keys for each Query.
# Every row should sum to approximately 1.
print("Sum of Attention Weights:")
print(attention_weights.sum(dim=-1))



# Multiply attention weights with Value vectors.
# Attention weights decide how much information to take from each Value.
# Shape: [2, 3, 3] @ [2, 3, 4] -> [2, 3, 4]
attention_output = attention_weights @ values

# Print the contextual representations created by attention.
print("Attention Output:")
print(attention_output)

# Print the shape of the final output.
print("Attention Output Shape:", attention_output.shape)



#Casual Masking - tries to mask the info for future tokens
#Basically - For the A B C D , A should have only A's info, B should have A, B's info and so on

# Create a lower triangular causal mask.
# 1 means the position is allowed; 0 means it is a future position.
causal_mask = torch.tril(torch.ones(block_size, block_size))

# Replace scores at future positions with negative infinity.
# causal_mask == 0 identifies the positions that must be blocked.
masked_attention_scores = scaled_attention_scores.masked_fill(
    causal_mask == 0,
    float('-inf')
)

# Print attention scores after applying the causal mask.
print("Masked Attention Scores:")
print(masked_attention_scores)

# Apply softmax after masking.
# Future positions containing -inf will receive exactly zero probability.
attention_weights = torch.softmax(masked_attention_scores, dim=-1)

# Print the final causal attention weights.
print("Causal Attention Weights:")
print(attention_weights)


#Recalculate Attention Weights

# Combine Value vectors using causal attention weights.
# Each token can now collect information only from itself and previous tokens.
# Shape: [2, 3, 3] @ [2, 3, 4] -> [2, 3, 4]
causal_attention_output = attention_weights @ values

# Print the final causal attention output.
print("Causal Attention Output:")
print(causal_attention_output)

# Print the output shape.
print("Causal Attention Output Shape:", causal_attention_output.shape)
