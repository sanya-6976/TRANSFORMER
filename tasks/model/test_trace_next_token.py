import pytest
import torch
from torch import nn

from tasks.model.generation import _sampling_probabilities
from tasks.model.trace_next_token import (
    STRATEGIES,
    run_comparison,
    trace_strategy,
)


class ToyTokenizer:
    tokens = tuple("abcdefghijklmnopqrstuvwx")
    vocab_size = len(tokens)

    def encode(self, text):
        return [self.tokens.index(character) for character in text]

    def decode(self, token_ids, skip_special_tokens=False):
        return "".join(self.tokens[token_id] for token_id in token_ids)


class RecordingModel(nn.Module):
    def __init__(self, vocab_size=24):
        super().__init__()
        self.anchor = nn.Parameter(torch.tensor(0.25))
        self.vocab_size = vocab_size
        self.inputs = []
        self.final_logits = []

    def forward(self, token_ids):
        self.inputs.append(token_ids.detach().clone())
        positions = torch.arange(
            self.vocab_size,
            dtype=torch.float32,
            device=token_ids.device,
        )
        sequence_offsets = torch.arange(
            token_ids.shape[1],
            dtype=torch.float32,
            device=token_ids.device,
        ).view(1, -1, 1)
        logits = positions.view(1, 1, -1) + 10 * sequence_offsets
        logits = logits.expand(
            token_ids.shape[0],
            token_ids.shape[1],
            self.vocab_size,
        )
        logits = logits + self.anchor
        self.final_logits.append(logits[0, -1].detach().clone())
        return logits


def _trace(model, settings=None, prompt="ab", **kwargs):
    return trace_strategy(
        model=model,
        tokenizer=ToyTokenizer(),
        prompt=prompt,
        device=torch.device("cpu"),
        block_size=8,
        strategy_settings=settings or STRATEGIES[0],
        **kwargs,
    )


def test_trace_generates_requested_count_appending_and_reusing_context():
    model = RecordingModel()
    result = _trace(model, max_new_tokens=3)

    assert len(result["generated_token_ids"]) == 3
    assert len(result["steps"]) == 3
    assert all(
        0 <= token_id < ToyTokenizer.vocab_size
        for token_id in result["generated_token_ids"]
    )
    assert model.inputs[0].tolist() == [[0, 1]]
    for index in range(1, 3):
        assert model.inputs[index].tolist() == [
            result["steps"][index - 1]["updated_sequence_token_ids"]
        ]
    for index, step in enumerate(result["steps"]):
        assert len(step["updated_sequence_token_ids"]) == 3 + index
        assert step["updated_sequence_token_ids"][-1] == (step["selected_token_id"])


def test_logits_are_from_final_position_and_distributions_are_valid():
    model = RecordingModel()
    result = _trace(model, max_new_tokens=2)

    for index, step in enumerate(result["steps"]):
        assert step["logits_shape"] == [
            1,
            len(model.inputs[index][0]),
            model.vocab_size,
        ]
        assert step["final_position_logits"] == (model.final_logits[index].tolist())
        raw = torch.tensor(step["raw_model_probabilities"])
        selection = torch.tensor(step["selection_probabilities"])
        assert torch.isfinite(raw).all()
        assert torch.isfinite(selection).all()
        assert torch.all(raw >= 0)
        assert torch.all(selection >= 0)
        assert raw.sum().item() == pytest.approx(1.0)
        assert selection.sum().item() == pytest.approx(1.0)


def test_greedy_selects_highest_logit_and_reports_raw_probability():
    result = _trace(RecordingModel(), max_new_tokens=1)
    step = result["steps"][0]
    logits = torch.tensor(step["final_position_logits"])

    assert step["selected_token_id"] == torch.argmax(logits).item()
    assert step["selection_method"] == "deterministic argmax"
    assert step["selected_token_probability"] == pytest.approx(
        step["raw_model_probabilities"][step["selected_token_id"]]
    )


@pytest.mark.parametrize(
    "settings",
    [STRATEGIES[1], STRATEGIES[2], STRATEGIES[3], STRATEGIES[4]],
)
def test_sampling_probability_matches_distribution_used(settings):
    result = _trace(
        RecordingModel(),
        settings=settings,
        max_new_tokens=2,
        seed=17,
    )

    for step in result["steps"]:
        actual_distribution = torch.tensor(step["selection_probabilities"])
        selected_id = step["selected_token_id"]
        assert step["selected_token_probability"] == pytest.approx(
            actual_distribution[selected_id].item()
        )
        assert actual_distribution[selected_id].item() > 0


def test_top_k_retains_no_more_than_k_candidates():
    logits = torch.tensor([[6.0, 5.0, 4.0, 3.0, 2.0, 1.0]])
    probabilities = _sampling_probabilities(
        logits,
        top_k=2,
    )

    assert torch.count_nonzero(probabilities).item() <= 2


def test_top_p_retains_the_nucleus_required_by_existing_implementation():
    probabilities = torch.tensor([[0.50, 0.30, 0.15, 0.05]])
    logits = probabilities.log()
    filtered = _sampling_probabilities(logits, top_p=0.81)

    assert torch.nonzero(filtered[0], as_tuple=True)[0].tolist() == [0, 1, 2]
    assert filtered.sum().item() == pytest.approx(1.0)


def test_trace_does_not_change_parameters_or_model_mode():
    model = RecordingModel()
    model.train()
    original_parameter = model.anchor.detach().clone()

    _trace(model, max_new_tokens=2)

    assert model.training is True
    assert torch.equal(model.anchor.detach(), original_parameter)

    model.eval()
    _trace(model, max_new_tokens=1)
    assert model.training is False


def test_comparison_restarts_each_strategy_from_original_prompt():
    model = RecordingModel()
    results = run_comparison(
        model=model,
        tokenizer=ToyTokenizer(),
        prompt="ab",
        device=torch.device("cpu"),
        block_size=8,
        max_new_tokens=1,
        seed=42,
    )

    assert len(results) == 5
    for strategy_index in range(5):
        assert model.inputs[strategy_index].tolist() == [[0, 1]]
        assert results[strategy_index]["prompt_token_ids"] == [0, 1]


@pytest.mark.parametrize("prompt", ["", "  ", None])
def test_invalid_prompt_is_rejected(prompt):
    with pytest.raises((TypeError, ValueError)):
        _trace(RecordingModel(), prompt=prompt, max_new_tokens=1)


@pytest.mark.parametrize(
    ("length", "error"),
    [(-1, ValueError), (1.5, TypeError), (True, TypeError)],
)
def test_invalid_generation_length_is_rejected(length, error):
    with pytest.raises(error):
        _trace(RecordingModel(), max_new_tokens=length)


def test_zero_generation_length_returns_empty_trace():
    result = _trace(RecordingModel(), max_new_tokens=0)

    assert result["generated_token_ids"] == []
    assert result["steps"] == []
    assert result["average_selected_token_probability"] is None
