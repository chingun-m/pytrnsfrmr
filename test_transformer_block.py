
import torch
from transformer_block import TransformerBlock

block = TransformerBlock()

x = torch.randn(2, 10, 64)
output = block(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)
print("All outputs finite:", torch.isfinite(output).all().item())

loss = output.square().mean()
loss.backward()

print(
    "Gradients computed:",
    all(
        p.grad is not None
        for p in block.parameters()
        if p.requires_grad
    )
)
