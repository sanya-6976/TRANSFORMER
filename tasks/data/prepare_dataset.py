
from pathlib import Path


def prepare_dataset(
    input_path="data/raw/tinyshakespeare.txt",
    output_dir="data/processed",
    train_ratio=0.90
):
    input_path = Path(input_path)
    output_dir = Path(output_dir)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {input_path}"
        )

    if not 0 < train_ratio < 1:
        raise ValueError(
            "train_ratio must be between 0 and 1"
        )

    # Read original dataset
    text = input_path.read_text(encoding="utf-8")

    if not text:
        raise ValueError("Dataset is empty")

    # Calculate chronological split
    split_index = int(len(text) * train_ratio)

    train_text = text[:split_index]
    val_text = text[split_index:]

    if not train_text or not val_text:
        raise ValueError("Dataset split produced an empty section")

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save both portions
    train_path = output_dir / "train.txt"
    val_path = output_dir / "validation.txt"

    train_path.write_text(
        train_text,
        encoding="utf-8"
    )

    val_path.write_text(
        val_text,
        encoding="utf-8"
    )

    print("Dataset preparation complete!")
    print(f"Original characters: {len(text):,}")
    print(f"Training characters: {len(train_text):,}")
    print(f"Validation characters: {len(val_text):,}")
    print(f"Training ratio: {len(train_text) / len(text):.2%}")
    print(f"Validation ratio: {len(val_text) / len(text):.2%}")

    print(f"Training file: {train_path}")
    print(f"Validation file: {val_path}")

    return train_text, val_text


if __name__ == "__main__":
    prepare_dataset()
