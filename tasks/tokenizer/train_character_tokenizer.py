from pathlib import Path

from tasks.tokenizer.character_tokenizer import CharacterTokenizer


def main():
    train_path =  Path("data/processed/train.txt")

    if not train_path.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {train_path}"
        )

   # Read training text only
    train_text = train_path.read_text(encoding="utf-8")

    if not train_text:
        raise ValueError("Training dataset is empty")

    print("Training CharacterTokenizer...")

    tokenizer = CharacterTokenizer()

    # Learn vocabulary
    tokenizer.train(train_text)

    print("\nTokenizer training complete!")

    print(f"Training characters: {len(train_text):,}")
    print(f"Vocabulary size: {tokenizer.vocab_size:,}")

    #show vocubulary 
    print("\nFirst 30 vocabulary entries:")

    for token, token_id in list(tokenizer.token_to_id.items())[:30]:

        print(f"{token!r:12} -> {token_id}")

    # Test encoding and decoding
    sample_text = train_text[:100]

    encoded = tokenizer.encode(sample_text)
    decoded = tokenizer.decode(encoded)

    print("\nEncoding and decoding test:")
    print(f"Original: {sample_text!r}")
    print(f"Encoded IDs: {encoded[:30]}")
    print(f"Decoded: {decoded!r}")

    assert decoded == sample_text

    print("\nRound-trip test passed!")

    # Save trained tokenizer
    save_path = Path("data/tokenized/character_tokenizer.json")

    tokenizer.save(save_path)
if __name__ == "__main__":
    main()