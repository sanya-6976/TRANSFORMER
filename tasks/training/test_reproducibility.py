import random

import numpy as np
import pytest
import torch
from torch import nn

from tasks.training.checkpoint import (
    load_checkpoint,
    save_checkpoint,
)
from tasks.training.reproducibility import (
    capture_rng_state,
    restore_rng_state,
    seed_everything,
)
from tasks.training.trainer import train_model


class TinyDeterministicModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(8, 6)
        self.projection = nn.Linear(6, 8)

    def forward(self, token_ids):
        return self.projection(self.embedding(token_ids))


def _make_optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=0.001)


def _make_scheduler(optimizer):
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: 1.0 / (1.0 + 0.01 * step),
    )


def _train(
    model,
    optimizer,
    data,
    output_dir,
    max_steps,
    start_step=0,
    history=None,
    best_val_loss=None,
    scheduler=None,
):
    return train_model(
        model=model,
        train_data=data,
        val_data=data,
        optimizer=optimizer,
        batch_size=2,
        block_size=4,
        max_steps=max_steps,
        eval_interval=2,
        eval_iters=2,
        device="cpu",
        max_grad_norm=1.0,
        latest_checkpoint_path=output_dir / "latest.pt",
        best_checkpoint_path=output_dir / "best.pt",
        loss_plot_path=output_dir / "loss.png",
        start_step=start_step,
        initial_history=history,
        best_val_loss=best_val_loss,
        extra_config={"seed": 2024, "deterministic": True},
        scheduler=scheduler,
    )


def _assert_nested_equal(expected, actual):
    if isinstance(expected, torch.Tensor):
        assert torch.equal(expected, actual)
    elif isinstance(expected, dict):
        assert expected.keys() == actual.keys()
        for key in expected:
            _assert_nested_equal(expected[key], actual[key])
    elif isinstance(expected, (list, tuple)):
        assert len(expected) == len(actual)
        for expected_item, actual_item in zip(expected, actual):
            _assert_nested_equal(expected_item, actual_item)
    else:
        assert expected == actual


def test_seed_everything_repeats_python_numpy_and_torch_streams():
    metadata = seed_everything(73)
    first = (
        random.random(),
        np.random.random(),
        torch.rand(3),
    )

    seed_everything(73)
    second = (
        random.random(),
        np.random.random(),
        torch.rand(3),
    )

    assert first[0] == second[0]
    assert first[1] == second[1]
    assert torch.equal(first[2], second[2])
    assert metadata["seed"] == 73
    assert metadata["deterministic_algorithms"] is True
    assert metadata["pytorch_version"] == str(torch.__version__)


def test_rng_state_capture_and_restore_repeats_all_cpu_streams():
    seed_everything(91)
    random.random()
    np.random.random()
    torch.rand(2)
    saved_state = capture_rng_state()
    expected = (
        random.random(),
        np.random.random(),
        torch.rand(3),
    )

    seed_everything(2)
    restore_rng_state(saved_state)
    actual = (
        random.random(),
        np.random.random(),
        torch.rand(3),
    )

    assert expected[0] == actual[0]
    assert expected[1] == actual[1]
    assert torch.equal(expected[2], actual[2])


def test_checkpoint_rng_is_weights_only_safe_and_restored(tmp_path):
    model = nn.Linear(3, 2)
    optimizer = _make_optimizer(model)
    checkpoint_path = tmp_path / "rng.pt"

    seed_everything(17)
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        step=0,
        history=[],
        path=checkpoint_path,
        config={"seed": 17},
    )
    expected = (
        random.random(),
        np.random.random(),
        torch.rand(2),
    )

    loaded = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    assert "rng_state" in loaded

    seed_everything(999)
    restored = load_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
    )
    actual = (
        random.random(),
        np.random.random(),
        torch.rand(2),
    )

    assert restored["rng_state_restored"] is True
    assert expected[0] == actual[0]
    assert expected[1] == actual[1]
    assert torch.equal(expected[2], actual[2])


def test_resume_matches_uninterrupted_training(tmp_path):
    data = torch.tensor(
        [index % 8 for index in range(64)],
        dtype=torch.long,
    )

    uninterrupted_dir = tmp_path / "uninterrupted"
    uninterrupted_dir.mkdir()
    seed_everything(2024)
    uninterrupted_model = TinyDeterministicModel()
    uninterrupted_optimizer = _make_optimizer(uninterrupted_model)
    uninterrupted_scheduler = _make_scheduler(uninterrupted_optimizer)
    uninterrupted_history = _train(
        uninterrupted_model,
        uninterrupted_optimizer,
        data,
        uninterrupted_dir,
        max_steps=5,
        scheduler=uninterrupted_scheduler,
    )

    split_dir = tmp_path / "split"
    split_dir.mkdir()
    seed_everything(2024)
    split_model = TinyDeterministicModel()
    split_optimizer = _make_optimizer(split_model)
    split_scheduler = _make_scheduler(split_optimizer)
    first_segment_history = _train(
        split_model,
        split_optimizer,
        data,
        split_dir,
        max_steps=3,
        scheduler=split_scheduler,
    )

    resumed_model = TinyDeterministicModel()
    resumed_optimizer = _make_optimizer(resumed_model)
    resumed_scheduler = _make_scheduler(resumed_optimizer)
    restored = load_checkpoint(
        split_dir / "latest.pt",
        resumed_model,
        resumed_optimizer,
        device="cpu",
        scheduler=resumed_scheduler,
    )
    assert restored["step"] == 2
    assert restored["rng_state_restored"] is True
    assert restored["scheduler_state_restored"] is True

    resumed_history = _train(
        resumed_model,
        resumed_optimizer,
        data,
        split_dir,
        max_steps=5,
        start_step=restored["step"] + 1,
        history=restored["history"],
        best_val_loss=min(record["val_loss"] for record in restored["history"]),
        scheduler=resumed_scheduler,
    )

    for name, expected_parameter in uninterrupted_model.state_dict().items():
        assert torch.equal(
            expected_parameter,
            resumed_model.state_dict()[name],
        )
    _assert_nested_equal(
        uninterrupted_optimizer.state_dict(),
        resumed_optimizer.state_dict(),
    )
    _assert_nested_equal(
        uninterrupted_scheduler.state_dict(),
        resumed_scheduler.state_dict(),
    )
    assert resumed_history == uninterrupted_history
    assert first_segment_history == uninterrupted_history[:2]


def test_legacy_checkpoint_without_rng_warns_and_remains_loadable(tmp_path):
    model = nn.Linear(3, 2)
    optimizer = _make_optimizer(model)
    checkpoint_path = tmp_path / "legacy.pt"
    torch.save(
        {
            "step": 4,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": [],
            "config": {},
        },
        checkpoint_path,
    )

    with pytest.warns(RuntimeWarning, match="has no RNG state"):
        restored = load_checkpoint(
            checkpoint_path,
            model,
            optimizer,
        )

    assert restored["rng_state_restored"] is False


def test_seed_rejects_invalid_values():
    with pytest.raises(TypeError, match="seed must be an integer"):
        seed_everything(True)
    with pytest.raises(ValueError, match="between 0 and 2\\*\\*32"):
        seed_everything(2**32)
