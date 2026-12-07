import pytest
import torch

from tasks.training.run_phase13_experiment import (
    candidate_id,
    cosine_learning_rate_multiplier,
    create_lr_scheduler,
)


@pytest.mark.parametrize("updates", [500, 1500])
def test_cosine_schedule_has_warmup_and_expected_endpoints(updates):
    multiplier = cosine_learning_rate_multiplier(updates)
    warmup_steps = max(1, round(updates * 0.05))

    assert multiplier(0) == pytest.approx(1 / warmup_steps)
    assert multiplier(warmup_steps - 1) == pytest.approx(1.0)
    assert multiplier(updates) == pytest.approx(0.1)


def test_constant_schedule_leaves_optimizer_without_scheduler():
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.AdamW([parameter], lr=0.0003)

    assert create_lr_scheduler(optimizer, "constant", 500) is None
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0003)


def test_cosine_schedule_uses_the_requested_learning_rate():
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.AdamW([parameter], lr=0.0003)

    scheduler = create_lr_scheduler(optimizer, "cosine", 500)

    assert scheduler is not None
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0003 / 25)


def test_candidate_ids_are_unique_and_restricted_to_approved_matrix():
    assert candidate_id(500, "constant", 42) == (
        "continuation-500-constant-seed42"
    )
    with pytest.raises(ValueError):
        candidate_id(1000, "constant", 42)
    with pytest.raises(ValueError):
        candidate_id(500, "cosine", 123)
