from pathlib import Path 

from tasks.tokenizer.bpe_tokenizer import BPETokenizer 

def main():

    train_path = Path("data/processed/train.txt")

    if not train_path.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {train_path}"
        )

    train_text = train_path.read_text(encoding="utf-8")

    if not train_text:
        raise ValueError("Training dataset is empty")

    print("TINY SHAKESPEARE BPE TRAINING")
    print("-" * 40)
    print(f"Training characters: {len(train_text):,}")

    num_merges = 500

    print(f"Requested BPE merges: {num_merges}")
    print("\nStarting BPE training...\n")

    tokenizer = BPETokenizer(num_merges=num_merges)
    tokenizer.train(train_text)

    print("\nBPE training completed!")
    print(f"Vocabulary size: {tokenizer.vocab_size:,}")
    print(f"Actual merges learned: {len(tokenizer.merges):,}")

    save_path = Path("data/tokenized/bpe_tokenizer.json")
    tokenizer.save(save_path)

    print(f"\nTokenizer saved to: {save_path}")


    sample_text = train_text[:200]
    encoded = tokenizer.encode(sample_text)
    decoded = tokenizer.decode(encoded)

    print("\nRound-trip verification:")
    print(f"Original characters: {len(sample_text)}")
    print(f"Encoded tokens: {len(encoded)}")
    print(f"Decoded matches original: {decoded == sample_text}")

    assert decoded == sample_text

    print("\nBPE training verification passed!")


if __name__ == "__main__":
    main()
