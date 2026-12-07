from pathlib import Path

import torch

from tasks.data.batch_loader import get_batch
from tasks.tokenizer.bpe_tokenizer import BPETokenizer


def prepare_bpe_data(
        train_path="data/processed/train.txt",
    val_path="data/processed/validation.txt",
    tokenizer_path="data/tokenized/bpe_tokenizer.json",
):

    train_path = Path(train_path)
    val_path = Path(val_path)
    tokenizer_path = Path(tokenizer_path)

    # 1. Verify required files exist.
    for path in (train_path, val_path, tokenizer_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    # 2. Load the trained BPE tokenizer.
    tokenizer = BPETokenizer.load(tokenizer_path)

    # 3. Read training and validation text.
    train_text = train_path.read_text(encoding="utf-8")
    val_text = val_path.read_text(encoding="utf-8")

    if not train_text or not val_text:
        raise ValueError("Training or validation text is empty")

    # 4. Encode both datasets.
    train_ids = tokenizer.encode(train_text)
    val_ids = tokenizer.encode(val_text)

    if not train_ids or not val_ids:
        raise ValueError("Tokenizer produced an empty dataset")

    # 5. Convert token IDs into PyTorch tensors.
    train_data = torch.tensor(
        train_ids,
        dtype=torch.long
    )

    val_data = torch.tensor(
        val_ids,
        dtype=torch.long
    )

    # 6. Validate token ID ranges.
    vocab_size = tokenizer.vocab_size

    for name, data in (
        ("training", train_data),
        ("validation", val_data)
    ):
        if data.min().item() < 0 or data.max().item() >= vocab_size:
            raise ValueError(
                f"Invalid token ID found in {name} data"
            )

    # 7. Verify that both datasets can produce batches without disturbing
    # global RNG state.
    test_batch_size = 4
    test_block_size = 64

    with torch.random.fork_rng(devices=[], enabled=True):
        train_x, train_y = get_batch(
            train_data,
            test_batch_size,
            test_block_size
        )

        val_x, val_y = get_batch(
            val_data,
            test_batch_size,
            test_block_size
        )

    assert train_x.shape == (4, 64)
    assert train_y.shape == (4, 64)
    assert val_x.shape == (4, 64)
    assert val_y.shape == (4, 64)

    # 8. Report results.
    print("\nBPE DATA PREPARATION")
    print("-" * 45)

    print(f"Vocabulary size: {vocab_size:,}")
    print(f"Training tokens: {len(train_data):,}")
    print(f"Validation tokens: {len(val_data):,}")

    print(f"\nTraining tensor shape: {train_data.shape}")
    print(f"Validation tensor shape: {val_data.shape}")

    print(f"Training dtype: {train_data.dtype}")
    print(f"Validation dtype: {val_data.dtype}")

    print("\nBatch verification:")
    print(f"Training input shape: {train_x.shape}")
    print(f"Training target shape: {train_y.shape}")
    print(f"Validation input shape: {val_x.shape}")
    print(f"Validation target shape: {val_y.shape}")

    print("\nBPE data preparation passed!")

    return train_data, val_data, tokenizer


if __name__ == "__main__":
    prepare_bpe_data()
