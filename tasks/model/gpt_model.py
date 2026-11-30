
import torch
import torch.nn as nn

from tasks.model.input_embedding import InputEmbedding
from tasks.model.transformer_stack import TransformerStack
from tasks.model.language_model_head import LanguageModelHead


class GPTModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        max_seq_len,
        embedding_dim,
        num_heads,
        num_layers,
        expansion_factor=4,
        dropout=0.0,
        tie_weights=True
    ):
        super().__init__()

        # 1. Token and positional embeddings
        self.input_embedding = InputEmbedding(
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            embedding_dim=embedding_dim
        )

        # 2. Transformer blocks
        self.transformer_stack = TransformerStack(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            expansion_factor=expansion_factor,
            dropout=dropout
        )

        # 3. Language model output head
        self.language_model_head = LanguageModelHead(
            embedding_dim=embedding_dim,
            vocab_size=vocab_size
        )

        self.max_seq_len = max_seq_len
        self.tie_weights = tie_weights

        # 4. Initialize model weights before tying parameters
        self.initialize_weights()

        # 5. Optionally tie token embedding and output projection weights
        if self.tie_weights:
            self.language_model_head.projection.weight = (
                self.input_embedding.token_embedding.embedding.weight
            )

    def initialize_weights(self):

        # Initialize embeddings, linear layers and LayerNorm layers
        for module in self.modules():

            if isinstance(module, nn.Embedding):
                nn.init.normal_(
                    module.weight,
                    mean=0.0,
                    std=0.02
                )

            elif isinstance(module, nn.Linear):
                nn.init.normal_(
                    module.weight,
                    mean=0.0,
                    std=0.02
                )

                if module.bias is not None:
                    nn.init.zeros_(module.bias)

            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        # Scale residual output projections to control activation growth
        num_layers = len(self.transformer_stack.blocks)
        residual_scale = (2 * num_layers) ** -0.5

        for block in self.transformer_stack.blocks:

            # Attention output projection
            nn.init.normal_(
                block.attention.output_projection.weight,
                mean=0.0,
                std=0.02 * residual_scale
            )

            # Second linear layer in the feed-forward network
            nn.init.normal_(
                block.feed_forward.network[2].weight,
                mean=0.0,
                std=0.02 * residual_scale
            )

    def forward(self, token_ids):

        # Check input dimensions
        if token_ids.ndim != 2:
            raise ValueError(
                "token_ids must have shape (batch_size, sequence_length)"
            )

        # Check maximum sequence length
        if token_ids.shape[1] > self.max_seq_len:
            raise ValueError(
                f"Sequence length cannot exceed {self.max_seq_len}"
            )

        # Step 1: Token and positional embeddings
        x = self.input_embedding(token_ids)

        # Step 2: Transformer processing
        x = self.transformer_stack(x)

        # Step 3: Generate vocabulary logits
        logits = self.language_model_head(x)

        return logits