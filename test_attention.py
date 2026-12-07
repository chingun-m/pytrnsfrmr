
import torch
from attention import CausalSelfAttention

attention = CausalSelfAttention()

x = torch.randn(2, 10, 64)
output = attention(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)
print("All outputs finite:", torch.isfinite(output).all().item())

# Verify that earlier outputs cannot depend on future inputs.
attention.eval()

x1 = torch.randn(1, 10, 64)
x2 = x1.clone()
x2[:, 5:, :] = torch.randn_like(x2[:, 5:, :])

with torch.no_grad():
    y1 = attention(x1)
    y2 = attention(x2)

print(
    "Earlier outputs unchanged:",
    torch.allclose(y1[:, :5, :], y2[:, :5, :])
)
