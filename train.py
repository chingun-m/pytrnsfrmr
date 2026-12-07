
import json
import torch

# Load the tokenized examples.
with open("tokenized_dataset.json", "r", encoding="utf-8") as f:
    examples = json.load(f)

# Use a sequence length our model supports.
CONTEXT_LENGTH = 256

# Keep examples within the context limit.
sequences = [
    example[:CONTEXT_LENGTH + 1]
    for example in examples
    if len(example) >= 2
]

# Split into training and validation examples.
split_index = max(1, int(len(sequences) * 0.9))

train_sequences = sequences[:split_index]
val_sequences = sequences[split_index:]

print("Total examples:", len(sequences))
print("Training examples:", len(train_sequences))
print("Validation examples:", len(val_sequences))
print("First sequence length:", len(sequences[0]))

# Demonstrate next-token alignment.
example = torch.tensor(sequences[0], dtype=torch.long)

inputs = example[:-1]
targets = example[1:]

print("Input shape:", inputs.shape)
print("Target shape:", targets.shape)
print("First five inputs:", inputs[:5].tolist())
print("First five targets:", targets[:5].tolist())

assert len(inputs) == len(targets)
assert torch.all(inputs >= 0)
assert torch.all(targets >= 0)

print("Data preparation checks passed!")
