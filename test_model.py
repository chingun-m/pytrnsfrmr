
import torch
from model import GPTModel

model = GPTModel()

token_ids = torch.randint(0, 357, (2, 10))
logits = model(token_ids)

print("Input shape:", token_ids.shape)
print("Output shape:", logits.shape)
print("Parameter count:", sum(p.numel() for p in model.parameters()))
print("All logits finite:", torch.isfinite(logits).all().item())

# Test the training path.
targets = torch.randint(0, 357, (2, 10))
loss = torch.nn.functional.cross_entropy(
    logits.reshape(-1, 357),
    targets.reshape(-1),
)
loss.backward()

print("Loss:", loss.item())
print("Backward pass successful:", True)
