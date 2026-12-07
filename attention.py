
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, embedding_dim=64, num_heads=4):
        super().__init__()

        assert embedding_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        # Project each token into queries, keys, and values.
        self.qkv = nn.Linear(embedding_dim, 3 * embedding_dim)

        # Combine the attention heads.
        self.output_projection = nn.Linear(
            embedding_dim, embedding_dim
        )

    def forward(self, x):
        batch_size, sequence_length, embedding_dim = x.shape

        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        # Split the embedding into multiple attention heads.
        q = q.view(
            batch_size, sequence_length,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        k = k.view(
            batch_size, sequence_length,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        v = v.view(
            batch_size, sequence_length,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        # Attention scores: how relevant each earlier token is.
        scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)

        # Block future positions.
        mask = torch.triu(
            torch.ones(
                sequence_length, sequence_length,
                device=x.device, dtype=torch.bool
            ),
            diagonal=1
        )

        scores = scores.masked_fill(mask, float("-inf"))

        weights = F.softmax(scores, dim=-1)

        # Weighted combination of value vectors.
        output = weights @ v

        # Join the heads back together.
        output = output.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, embedding_dim
        )

        return self.output_projection(output)
