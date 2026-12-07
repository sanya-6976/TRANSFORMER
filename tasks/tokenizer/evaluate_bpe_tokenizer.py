from pathlib import Path

from tasks.tokenizer.bpe_tokenizer import BPETokenizer


def main():
    train_path = Path("data/processed/train.txt")
    val_path = Path("data/processed/validation.txt")
    tokenizer_path = Path("data/tokenized/bpe_tokenizer.json")

    for path in (train_path , val_path , tokenizer_path):

        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    train_text = train_path.read_text(encoding="utf-8")
    val_text = val_path.read_text(encoding="utf-8")

    tokenizer = BPETokenizer.load(tokenizer_path)

    train_ids = tokenizer.encode(train_text)
    val_ids = tokenizer.encode(val_text)

    unknown_id = tokenizer.token_to_id["<UNK>"]

    unknown_count = val_ids.count(unknown_id)
    unknown_percentage = (
        unknown_count / len(val_ids) * 100
        if val_ids else 0
    )

    decoded_validation = tokenizer.decode(val_ids)

    print("\nBPE TOKENIZER EVALUATION")
    print("-" * 45)

    print(f"Vocabulary size: {tokenizer.vocab_size:,}")
    print(f"Number of merges: {len(tokenizer.merges):,}")

    print(f"\nTraining characters: {len(train_text):,}")
    print(f"Training tokens: {len(train_ids):,}")

    print(f"\nValidation characters: {len(val_text):,}")
    print(f"Validation tokens: {len(val_ids):,}")

    print(f"\nUnknown validation tokens: {unknown_count:,}")
    print(f"Unknown percentage: {unknown_percentage:.4f}%")

    print("\nCompression statistics:")

    print(
        f"Training tokens per character: "
        f"{len(train_ids) / len(train_text):.4f}"
    )

    print(
        f"Validation tokens per character: "
        f"{len(val_ids) / len(val_text):.4f}"
    )

    print("\nRound-trip verification:")
    print(f"Validation decoded exactly: {decoded_validation == val_text}")

    if unknown_count == 0:
        assert decoded_validation == val_text
        print("Validation round-trip test passed!")
    else:
        print(
            "Exact round-trip is not possible because "
            "unknown characters were encountered."
        )

    print("\nBPE evaluation completed!")


if __name__ == "__main__":
    main()