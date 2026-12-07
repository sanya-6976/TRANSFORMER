import pytest
import torch
import torch.nn.functional as F

from tasks.model.language_model_loss import LanguageModelLoss


def test_loss_matches_tokenwise_cross_entropy():
    logits = torch.tensor(
        [
            [[2.0, 0.0, -1.0], [0.0, 1.0, 2.0]],
            [[-1.0, 2.0, 0.0], [1.0, 0.0, -1.0]],
        ],
        requires_grad=True,
    )
    targets = torch.tensor([[0, 2], [1, 0]], dtype=torch.long)

    actual = LanguageModelLoss()(logits, targets)
    expected = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
    )

    torch.testing.assert_close(actual, expected)


def test_loss_rejects_mismatched_target_dimensions():
    logits = torch.zeros(2, 3, 5)
    targets = torch.zeros(2, 2, dtype=torch.long)

    with pytest.raises(ValueError, match="dimensions must match"):
        LanguageModelLoss()(logits, targets)


def test_loss_rejects_non_long_targets():
    logits = torch.zeros(1, 2, 5)
    targets = torch.zeros(1, 2, dtype=torch.int32)

    with pytest.raises(TypeError, match="torch.long"):
        LanguageModelLoss()(logits, targets)


def test_loss_rejects_non_finite_result():
    logits = torch.tensor([[[float("nan"), 0.0]]])
    targets = torch.tensor([[0]], dtype=torch.long)

    with pytest.raises(FloatingPointError, match="must be finite"):
        LanguageModelLoss()(logits, targets)


torch.manual_seed(42)

batch_size = 2
sequence_length = 4
vocab_size = 1000

# Simulated GPT logits
logits = torch.randn(
    batch_size,
    sequence_length,
    vocab_size,
    requires_grad=True
)

# Correct next-token IDs
targets = torch.randint(
    0,
    vocab_size,
    (batch_size, sequence_length)
)

# Initialize loss function
loss_function = LanguageModelLoss()

# Calculate loss
loss = loss_function(logits, targets)

print("Logits shape:", logits.shape)
print("Targets shape:", targets.shape)
print("Loss:", loss.item())

# Verify scalar loss
assert loss.ndim == 0

# Verify finite loss
assert torch.isfinite(loss)

print("Loss calculation passed!")

# Backpropagation
loss.backward()

assert logits.grad is not None

print("Gradients calculated:", logits.grad is not None)

print("\nAll language model loss tests passed!")
