import pytest
import torch
from torch import nn

from tasks.model.generation import (
    _apply_repetition_and_frequency_penalties,
    generate,
)


class FixedTokenModel(nn.Module):
    def __init__(self, token_id=1, vocab_size=4):
        super().__init__()
        self.token_id = token_id
        self.vocab_size = vocab_size
        self.calls = 0

    def forward(self, token_ids):
        self.calls += 1
        logits = torch.zeros(
            token_ids.shape[0],
            token_ids.shape[1],
            self.vocab_size,
        )
        logits[..., self.token_id] = 10.0
        return logits


class PerCallBatchModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, token_ids):
        predictions = ([2, 3], [3, 2])[self.calls]
        self.calls += 1
        logits = torch.zeros(token_ids.shape[0], token_ids.shape[1], 4)
        logits[0, :, predictions[0]] = 10.0
        logits[1, :, predictions[1]] = 10.0
        return logits


class SeenTokenPreferenceModel(nn.Module):
    def forward(self, token_ids):
        logits = torch.zeros(token_ids.shape[0], token_ids.shape[1], 3)
        logits[..., 0] = 4.0
        logits[..., 1] = 3.5
        return logits


def test_repetition_penalty_applies_sign_aware_adjustment_only_to_seen_tokens():
    logits = torch.tensor([[2.0, -2.0, 3.0, -3.0]])
    input_ids = torch.tensor([[0, 1, 1]])

    adjusted = _apply_repetition_and_frequency_penalties(
        logits,
        input_ids,
        repetition_penalty=2.0,
        frequency_penalty=0.0,
    )

    assert adjusted.tolist() == [[1.0, -4.0, 3.0, -3.0]]


def test_frequency_penalty_subtracts_token_count_times_penalty():
    logits = torch.tensor([[2.0, 4.0, -1.0]])
    input_ids = torch.tensor([[1, 1, 2]])

    adjusted = _apply_repetition_and_frequency_penalties(
        logits,
        input_ids,
        repetition_penalty=1.0,
        frequency_penalty=0.5,
    )

    assert adjusted.tolist() == [[2.0, 3.0, -1.5]]


def test_neutral_penalties_leave_logits_unchanged():
    logits = torch.randn(2, 5)
    input_ids = torch.tensor([[0, 1], [2, 2]])

    adjusted = _apply_repetition_and_frequency_penalties(
        logits,
        input_ids,
        repetition_penalty=1.0,
        frequency_penalty=0.0,
    )

    assert adjusted is logits


def test_penalties_change_selection_only_when_explicitly_configured():
    model = SeenTokenPreferenceModel()
    prompt = torch.tensor([[0]])

    unpenalized = generate(
        model,
        prompt,
        max_new_tokens=1,
        block_size=4,
    )
    penalized = generate(
        model,
        prompt,
        max_new_tokens=1,
        block_size=4,
        repetition_penalty=2.0,
    )

    assert unpenalized[0, -1].item() == 0
    assert penalized[0, -1].item() == 1


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("repetition_penalty", 0.9),
        ("repetition_penalty", float("inf")),
        ("frequency_penalty", -0.1),
        ("frequency_penalty", float("nan")),
    ],
)
def test_invalid_penalties_are_rejected(name, value):
    model = FixedTokenModel()
    with pytest.raises(ValueError):
        generate(
            model,
            torch.tensor([[0]]),
            max_new_tokens=1,
            block_size=4,
            **{name: value},
        )


def test_penalty_overflow_is_reported():
    model = FixedTokenModel()

    with pytest.raises(
        ValueError,
        match="Penalty transformations produced non-finite logits",
    ):
        generate(
            model,
            torch.tensor([[0, 0]]),
            max_new_tokens=1,
            block_size=4,
            frequency_penalty=1e308,
        )


def test_stop_token_is_included_and_stops_single_sequence_generation():
    model = FixedTokenModel(token_id=2)
    model.train()

    output = generate(
        model,
        torch.tensor([[0]]),
        max_new_tokens=5,
        block_size=4,
        stop_token_ids=[2],
    )

    assert output.tolist() == [[0, 2]]
    assert model.calls == 1
    assert model.training is True


def test_finished_batch_rows_are_padded_until_all_rows_stop():
    model = PerCallBatchModel()

    output = generate(
        model,
        torch.tensor([[0], [1]]),
        max_new_tokens=5,
        block_size=4,
        stop_token_ids=[2],
        pad_token_id=0,
    )

    assert output.tolist() == [[0, 2, 0], [1, 3, 2]]
    assert model.calls == 2


def test_generation_without_stop_ids_still_uses_max_new_tokens():
    model = FixedTokenModel(token_id=1)

    output = generate(
        model,
        torch.tensor([[0]]),
        max_new_tokens=3,
        block_size=4,
    )

    assert output.tolist() == [[0, 1, 1, 1]]
    assert model.calls == 3


def test_invalid_stop_controls_are_rejected():
    model = FixedTokenModel()

    with pytest.raises(ValueError, match="cannot be empty"):
        generate(
            model,
            torch.tensor([[0]]),
            max_new_tokens=1,
            block_size=4,
            stop_token_ids=[],
        )

    with pytest.raises(ValueError, match="outside the model vocabulary"):
        generate(
            model,
            torch.tensor([[0]]),
            max_new_tokens=1,
            block_size=4,
            stop_token_ids=[4],
        )

    with pytest.raises(ValueError, match="requires stop_token_ids"):
        generate(
            model,
            torch.tensor([[0]]),
            max_new_tokens=1,
            block_size=4,
            pad_token_id=0,
        )
