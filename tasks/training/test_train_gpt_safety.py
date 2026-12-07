import pytest

from tasks.training import train_gpt


@pytest.mark.parametrize(
    "destination_name",
    ["latest_checkpoint.pt", "best_checkpoint.pt"],
)
def test_baseline_training_refuses_existing_checkpoint_destination(
    tmp_path,
    monkeypatch,
    destination_name,
):
    latest_path = tmp_path / "latest_checkpoint.pt"
    best_path = tmp_path / "best_checkpoint.pt"
    (tmp_path / destination_name).write_bytes(b"preserve")

    monkeypatch.setattr(train_gpt, "LATEST_CHECKPOINT", latest_path)
    monkeypatch.setattr(train_gpt, "BEST_CHECKPOINT", best_path)

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        train_gpt._ensure_checkpoint_destinations_available()

    assert (tmp_path / destination_name).read_bytes() == b"preserve"


def test_baseline_training_allows_fresh_checkpoint_destinations(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        train_gpt,
        "LATEST_CHECKPOINT",
        tmp_path / "latest_checkpoint.pt",
    )
    monkeypatch.setattr(
        train_gpt,
        "BEST_CHECKPOINT",
        tmp_path / "best_checkpoint.pt",
    )

    train_gpt._ensure_checkpoint_destinations_available()
