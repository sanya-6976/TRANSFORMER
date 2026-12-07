from tasks.training.investigate_phase14_1 import architecture_from_checkpoint


def test_architecture_from_original_flat_config():
    config = {"vocab_size": 569, "block_size": 64}

    assert architecture_from_checkpoint({"config": config}) is config


def test_architecture_from_candidate_nested_config():
    architecture = {"vocab_size": 569, "block_size": 64}
    config = {"experiment": {"architecture": architecture}}

    assert (
        architecture_from_checkpoint({"config": config})
        is architecture
    )
