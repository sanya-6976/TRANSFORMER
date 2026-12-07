import pytest
import torch
from torch import nn

from tasks.training.benchmark_gpu import (
    assert_model_device,
    state_fingerprint,
)


def test_model_device_assertion_accepts_matching_device():
    model = nn.Linear(3, 2).to("cpu")

    assert_model_device(model, "cpu")


def test_model_device_assertion_reports_mismatched_device():
    model = nn.Linear(3, 2).to("cpu")

    with pytest.raises(RuntimeError, match="not on meta"):
        assert_model_device(model, "meta")


def test_state_fingerprint_is_stable_and_tracks_parameter_changes():
    model = nn.Linear(3, 2)
    original = state_fingerprint(model.state_dict())
    assert state_fingerprint(model.state_dict()) == original

    with torch.no_grad():
        model.weight[0, 0].add_(1.0)

    assert state_fingerprint(model.state_dict()) != original
