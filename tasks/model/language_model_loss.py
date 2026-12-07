
import torch
from torch import nn


class LanguageModelLoss(nn.Module):

    def __init__(self):
        super().__init__()

        self.loss_function = nn.CrossEntropyLoss()

    def forward(self, logits, targets):

        if logits.ndim != 3:
            raise ValueError(
                "logits must have shape (batch_size, sequence_length, vocab_size)"
            )

        if targets.ndim != 2:
            raise ValueError(
                "targets must have shape (batch_size, sequence_length)"
            )

        if targets.shape != logits.shape[:2]:
            raise ValueError(
                "targets dimensions must match logits batch and sequence dimensions"
            )

        if targets.dtype != torch.long:
            raise TypeError("targets must have dtype torch.long")

        # Get dimensions
        batch_size, sequence_length, vocab_size = logits.shape

        # Flatten logits: (B, T, V) -> (B*T, V)
        logits = logits.reshape(
            batch_size * sequence_length,
            vocab_size
        )

        # Flatten targets: (B, T) -> (B*T)
        targets = targets.reshape(
            batch_size * sequence_length
        )

        # Calculate cross-entropy loss
        loss = self.loss_function(logits, targets)

        if not torch.isfinite(loss):
            raise FloatingPointError(
                "Language model loss must be finite"
            )

        return loss

