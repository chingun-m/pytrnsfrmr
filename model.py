
import torch
import torch.nn as nn

from transformer_block import TransformerBlock


class GPTModel(nn.Module):
    def __init__(
        self,
        vocab_size=357,
        embedding_dim=64,
        context_length=256,
        num_heads=4,
        num_layers=2,
    ):
        super().__init__()

        self.context_length = context_length

        self.token_embedding = nn.Embedding(
            vocab_size, embedding_dim
        )
        self.position_embedding = nn.Embedding(
            context_length, embedding_dim
        )

        self.blocks = nn.Sequential(
            *[
                TransformerBlock(embedding_dim, num_heads)
                for _ in range(num_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(embedding_dim)
        self.output_head = nn.Linear(embedding_dim, vocab_size)

    def forward(self, token_ids):
        batch_size, sequence_length = token_ids.shape

        if sequence_length > self.context_length:
            raise ValueError("Sequence exceeds context length")

        positions = torch.arange(
            sequence_length, device=token_ids.device
        )

        x = self.token_embedding(token_ids)
        x = x + self.position_embedding(positions)

        x = self.blocks(x)
        x = self.final_norm(x)

        logits = self.output_head(x)

        return logits
