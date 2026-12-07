import pytest

from tasks.training.evaluate_phase13_7 import _model_architecture

MODEL_CONFIG = {
    "vocab_size": 569,
    "block_size": 64,
    "embedding_dim": 128,
    "num_heads": 4,
    "num_layers": 6,
    "expansion_factor": 4,
    "dropout": 0.0,
    "tie_weights": True,
}


def test_model_architecture_reads_original_flat_checkpoint_config():
    checkpoint_config = {**MODEL_CONFIG, "batch_size": 2}

    assert _model_architecture(checkpoint_config, "original.pt") is checkpoint_config


def test_model_architecture_reads_nested_phase13_checkpoint_config():
    checkpoint_config = {
        "batch_size": 2,
        "experiment": {"architecture": MODEL_CONFIG},
    }

    assert _model_architecture(checkpoint_config, "candidate.pt") is MODEL_CONFIG


def test_model_architecture_rejects_missing_architecture():
    with pytest.raises(TypeError, match="no model architecture"):
        _model_architecture({"experiment": {}}, "invalid.pt")
