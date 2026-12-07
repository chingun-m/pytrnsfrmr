
import torch.nn as nn

from attention import CausalSelfAttention


class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim=64, num_heads=4):
        super().__init__()

        self.norm1 = nn.LayerNorm(embedding_dim)
        self.attention = CausalSelfAttention(
            embedding_dim, num_heads
        )

        self.norm2 = nn.LayerNorm(embedding_dim)

        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_dim, 4 * embedding_dim),
            nn.GELU(),
            nn.Linear(4 * embedding_dim, embedding_dim),
        )

    def forward(self, x):
        # Attention sublayer with a residual connection.
        x = x + self.attention(self.norm1(x))

        # Feed-forward sublayer with a residual connection.
        x = x + self.feed_forward(self.norm2(x))

        return x
