import pytest
import torch

from tasks.training.evaluate_full_dataset import (
    DEFAULT_CHECKPOINT_PATH,
    evaluate_full_dataset,
)


def test_full_dataset_evaluation_defaults_to_selected_checkpoint():
    assert DEFAULT_CHECKPOINT_PATH.name == "best_checkpoint.pt"
    assert DEFAULT_CHECKPOINT_PATH.parent.name == "shakespeare_continuation"


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.zeros(1, 2))
        self.dropout = torch.nn.Dropout(p=0.5)

    def forward(self, token_ids):
        batch_size, sequence_length = token_ids.shape
        logits = self.logits.expand(batch_size, sequence_length, 2)
        return self.dropout(logits)


@pytest.mark.parametrize("initial_mode", [True, False])
def test_full_dataset_evaluation_restores_model_mode(initial_mode):
    model = TinyModel()
    model.train(initial_mode)
    data = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long)

    cross_entropy, targets = evaluate_full_dataset(
        model=model,
        data=data,
        block_size=4,
        device=torch.device("cpu"),
    )

    assert model.training is initial_mode
    assert targets == len(data) - 1
    assert torch.isfinite(torch.tensor(cross_entropy))
