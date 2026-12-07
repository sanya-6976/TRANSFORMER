
import torch
from torch import nn


class PositionalEmbedding(nn.Module):

    def __init__(self, max_seq_len, embedding_dim):

        super().__init__()

        # Create a learnable embedding for every position
        self.embedding = nn.Embedding(
            num_embeddings=max_seq_len,
            embedding_dim=embedding_dim
        )

    def forward(self, sequence_length):

        # Generate position IDs on the same device as the embedding weights
        positions = torch.arange(
            sequence_length,
            device=self.embedding.weight.device
        )

        # Retrieve positional vectors
        position_embeddings = self.embedding(positions)

        return position_embeddings
