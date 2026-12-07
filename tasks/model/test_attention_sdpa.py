import copy

import torch

from tasks.model.multi_head_casual_attention import MultiHeadCausalAttention


def test_sdpa_path_matches_manual_attention_and_gradients():
    torch.manual_seed(42)
    manual = MultiHeadCausalAttention(
        embedding_dim=16,
        num_heads=4,
    )
    optimized = copy.deepcopy(manual)
    manual_input = torch.randn(2, 7, 16, requires_grad=True)
    optimized_input = manual_input.detach().clone().requires_grad_(True)

    expected, attention_weights = manual(manual_input)
    actual, optimized_weights = optimized(
        optimized_input,
        need_weights=False,
    )

    assert attention_weights.shape == (2, 4, 7, 7)
    assert optimized_weights is None
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    expected.square().mean().backward()
    actual.square().mean().backward()

    torch.testing.assert_close(
        optimized_input.grad,
        manual_input.grad,
        rtol=1e-5,
        atol=1e-6,
    )
    for (manual_name, manual_parameter), (
        optimized_name,
        optimized_parameter,
    ) in zip(
        manual.named_parameters(),
        optimized.named_parameters(),
        strict=True,
    ):
        assert manual_name == optimized_name
        torch.testing.assert_close(
            optimized_parameter.grad,
            manual_parameter.grad,
            rtol=1e-5,
            atol=1e-6,
        )


def test_attention_weights_remain_available_by_default():
    attention = MultiHeadCausalAttention(
        embedding_dim=16,
        num_heads=4,
    )

    output, attention_weights = attention(torch.randn(1, 5, 16))

    assert output.shape == (1, 5, 16)
    assert attention_weights.shape == (1, 4, 5, 5)
