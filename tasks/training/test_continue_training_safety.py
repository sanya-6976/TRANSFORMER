import pytest

from tasks.training import continue_training


@pytest.mark.parametrize(
    "destination_name",
    ["latest_checkpoint.pt", "best_checkpoint.pt"],
)
def test_continuation_refuses_existing_checkpoint_destination(
    tmp_path,
    monkeypatch,
    destination_name,
):
    latest_path = tmp_path / "latest_checkpoint.pt"
    best_path = tmp_path / "best_checkpoint.pt"
    (tmp_path / destination_name).write_bytes(b"preserve")

    monkeypatch.setattr(
        continue_training,
        "LATEST_CHECKPOINT_PATH",
        latest_path,
    )
    monkeypatch.setattr(
        continue_training,
        "BEST_CHECKPOINT_PATH",
        best_path,
    )

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        continue_training._ensure_checkpoint_destinations_available()

    assert (tmp_path / destination_name).read_bytes() == b"preserve"


def test_continuation_allows_fresh_checkpoint_destinations(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        continue_training,
        "LATEST_CHECKPOINT_PATH",
        tmp_path / "latest_checkpoint.pt",
    )
    monkeypatch.setattr(
        continue_training,
        "BEST_CHECKPOINT_PATH",
        tmp_path / "best_checkpoint.pt",
    )

    continue_training._ensure_checkpoint_destinations_available()
