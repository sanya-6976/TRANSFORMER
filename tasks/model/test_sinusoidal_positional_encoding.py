

import pytest
import torch

from tasks.model.sinusoidal_positional_encoding import SinusoidalPositionalEncoding


@pytest.mark.parametrize("embedding_dim", [3, 5])
def test_sinusoidal_encoding_supports_odd_embedding_dimensions(
    embedding_dim,
):
    encoding = SinusoidalPositionalEncoding(
        max_seq_len=4,
        embedding_dim=embedding_dim,
    )

    output = encoding(sequence_length=3)

    assert output.shape == (3, embedding_dim)
    assert torch.isfinite(output).all()


def test_sinusoidal_encoding_rejects_sequence_beyond_maximum():
    encoding = SinusoidalPositionalEncoding(
        max_seq_len=4,
        embedding_dim=3,
    )

    with pytest.raises(ValueError, match="configured maximum"):
        encoding(sequence_length=5)


max_seq_len = 10
embedding_dim = 4
sequence_length = 3

positional_encoding = SinusoidalPositionalEncoding(
    max_seq_len,
    embedding_dim
)

output = positional_encoding(sequence_length)

print("Positional Encoding:")
print(output)

print("\nOutput Shape:", output.shape)

print(
    "Trainable Parameters:",
    sum(p.numel() for p in positional_encoding.parameters()
        if p.requires_grad)
)

print("\nPosition 0:", output[0])
print("Position 1:", output[1])
print("Position 2:", output[2])
