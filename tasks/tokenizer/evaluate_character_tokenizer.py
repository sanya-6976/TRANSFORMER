from pathlib import Path

from tasks.tokenizer.character_tokenizer import CharacterTokenizer


def main():
    train_path = Path("data/processed/train.txt")
    val_path = Path("data/processed/validation.txt")

    tokenizer_path = Path(
        "data/tokenized/character_tokenizer.json"
    )

    # Check required files
    for path in [train_path, val_path, tokenizer_path]:
        if not path.exists():
            raise FileNotFoundError(f"Required file missing: {path}")


   # Load datasets
    train_text = train_path.read_text(encoding="utf-8")
    val_text = val_path.read_text(encoding="utf-8")

    # Load trained tokenizer
    tokenizer = CharacterTokenizer.load(tokenizer_path)

    # Encode both datasets
    train_ids = tokenizer.encode(train_text)
    val_ids = tokenizer.encode(val_text)

    # Count unknown tokens
    unknown_id = tokenizer.token_to_id[tokenizer.UNK_TOKEN]


    unknown_count = sum(
        token_id == unknown_id
        for token_id in val_ids
    )

    unknown_percentage = (
        unknown_count / len(val_ids) * 100
        if val_ids else 0
    )

    # Find unseen validation characters
    training_characters = set(train_text)
    validation_characters = set(val_text)

    unseen_characters = sorted(
        validation_characters - training_characters
    )

    print("\nCHARACTER TOKENIZER EVALUATION")
    print("-" * 40)

    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Training characters: {len(train_text):,}")
    print(f"Validation characters: {len(val_text):,}")

    print(f"\nTraining token count: {len(train_ids):,}")
    print(f"Validation token count: {len(val_ids):,}")

    print(f"\nUnknown validation tokens: {unknown_count:,}")
    print(f"Unknown percentage: {unknown_percentage:.4f}%")

    print(f"\nUnseen unique characters: {len(unseen_characters)}")
    print(f"Unseen characters: {unseen_characters}")

    # Character tokenizer should produce one ID per input character
    assert len(train_ids) == len(train_text)
    assert len(val_ids) == len(val_text)

    print("\nCharacter count verification passed!")
    print("Evaluation completed!")


if __name__ == "__main__":
    main()
