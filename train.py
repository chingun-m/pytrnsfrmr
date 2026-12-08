
import json
import random
import torch
import torch.nn.functional as F

from model import GPTModel

# Reproducibility
torch.manual_seed(42)
random.seed(42)

# Configuration
CONTEXT_LENGTH = 256
BATCH_SIZE = 4
EPOCHS = 100
LEARNING_RATE = 0.0003

# Load data
with open("tokenized_dataset.json", "r", encoding="utf-8") as f:
    examples = json.load(f)

sequences = [
    example[:CONTEXT_LENGTH + 1]
    for example in examples
    if len(example) >= 2
]

random.shuffle(sequences)

split_index = max(1, int(len(sequences) * 0.9))
train_sequences = sequences[:split_index]
val_sequences = sequences[split_index:]

def get_batch(data):
    # Randomly select examples, then select a chunk from each.
    selected = random.choices(data, k=BATCH_SIZE)

    inputs = []
    targets = []

    for sequence in selected:
        if len(sequence) > CONTEXT_LENGTH:
            start = random.randint(
                0, len(sequence) - CONTEXT_LENGTH - 1
            )
            chunk = sequence[start:start + CONTEXT_LENGTH + 1]
        else:
            chunk = sequence

        inputs.append(torch.tensor(chunk[:-1], dtype=torch.long))
        targets.append(torch.tensor(chunk[1:], dtype=torch.long))

    # Sequences in a batch may have different lengths.
    # Pad to the longest sequence in this batch.
    max_length = max(len(x) for x in inputs)

    x = torch.zeros((BATCH_SIZE, max_length), dtype=torch.long)
    y = torch.full((BATCH_SIZE, max_length), -100, dtype=torch.long)

    for i, (input_seq, target_seq) in enumerate(zip(inputs, targets)):
        x[i, :len(input_seq)] = input_seq
        y[i, :len(target_seq)] = target_seq

    return x, y


model = GPTModel()
optimizer = torch.optim.AdamW(
    model.parameters(), lr=LEARNING_RATE
)

print("Training examples:", len(train_sequences))
print("Validation examples:", len(val_sequences))
print("Parameters:", sum(p.numel() for p in model.parameters()))

for epoch in range(EPOCHS):
    model.train()
    x, y = get_batch(train_sequences)

    optimizer.zero_grad()

    logits = model(x)
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        y.reshape(-1),
        ignore_index=-100,
    )

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        model.eval()
        with torch.no_grad():
            val_losses = []

            for sequence in val_sequences:
                x_val = torch.tensor(
                    sequence[:-1], dtype=torch.long
                ).unsqueeze(0)
                y_val = torch.tensor(
                    sequence[1:], dtype=torch.long
                ).unsqueeze(0)

                val_logits = model(x_val)
                val_loss = F.cross_entropy(
                    val_logits.reshape(-1, val_logits.size(-1)),
                    y_val.reshape(-1),
                )
                val_losses.append(val_loss.item())

        avg_val_loss = sum(val_losses) / len(val_losses)

        print(
            f"Epoch {epoch + 1:3d}/{EPOCHS} | "
            f"Train loss: {loss.item():.4f} | "
            f"Validation loss: {avg_val_loss:.4f}"
        )

torch.save(model.state_dict(), "model.pth")
print("Model saved to model.pth")
