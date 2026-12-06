
import pytest
import torch

from tasks.model.multi_head_utils import (
    combine_heads,
    split_heads,
)


def test_split_heads_shape():
    """Splitting should create the expected number of heads."""
    batch_size = 2
    sequence_length = 3
    embedding_dim = 8
    num_heads = 2

    x = torch.randn(
        batch_size,
        sequence_length,
        embedding_dim,
    )

    result = split_heads(x, num_heads)

    assert result.shape == (2, 2, 3, 4)


def test_combine_heads_shape():
    """Combining should restore the original tensor dimensions."""
    x = torch.randn(2, 2, 3, 4)

    result = combine_heads(x)

    assert result.shape == (2, 3, 8)


def test_split_and_combine_preserve_values():
    """Splitting and recombining should preserve all values."""
    x = torch.randn(2, 3, 8)

    split = split_heads(x, num_heads=2)
    combined = combine_heads(split)

    assert torch.allclose(x, combined)


def test_split_heads_with_single_head():
    """A single attention head should preserve the embedding dimension."""
    x = torch.randn(2, 3, 8)

    result = split_heads(x, num_heads=1)

    assert result.shape == (2, 1, 3, 8)


def test_split_heads_with_invalid_divisibility():
    """Embedding dimensions not divisible by heads should be rejected."""
    x = torch.randn(2, 3, 7)

    with pytest.raises(RuntimeError):
        split_heads(x, num_heads=2)
