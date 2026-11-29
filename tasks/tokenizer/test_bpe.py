
import tempfile
from pathlib import Path

from tasks.tokenizer.bpe_tokenizer import BPETokenizer


def run_tests():
    training_text = (
        "Hello, world! How are you?\n"
    "hello hello hello "
    "world world "
    "hello world\n"
    "Shakespeare speaks!"
    )

    tokenizer = BPETokenizer(num_merges=20)
    tokenizer.train(training_text)

    assert tokenizer.vocab_size > 4
    print("Vocabulary training passed!")

    # Special tokens
    assert tokenizer.token_to_id["<PAD>"] == 0
    assert tokenizer.token_to_id["<UNK>"] == 1
    assert tokenizer.token_to_id["<BOS>"] == 2
    assert tokenizer.token_to_id["<EOS>"] == 3

    print("Special token tests passed!")

    # Round-trip test
    sample = "Hello, world!\n\nHow are you?"

    encoded = tokenizer.encode(sample)
    decoded = tokenizer.decode(encoded)

    if decoded != sample:
        print("\nROUND-TRIP DEBUG")
        print("Original:", repr(sample))
        print("Decoded: ", repr(decoded))
        print("Encoded IDs:", encoded)

        print("\nDecoded token pieces:")
        print([
            tokenizer.id_to_token.get(token_id, "<MISSING>")
            for token_id in encoded
        ])

        unknown_id = tokenizer.token_to_id["<UNK>"]

        print("\nUnknown token positions:")
        print([
            (index, token_id)
            for index, token_id in enumerate(encoded)
            if token_id == unknown_id
        ])

        raise AssertionError("BPE round-trip mismatch")

    print("Whitespace preservation passed!")
    print("Punctuation preservation passed!")
    print("Round-trip test passed!")

    # Word-boundary handling
    assert tokenizer.decode(
        tokenizer.encode("hello world")
    ) == "hello world"

    print("Word-boundary test passed!")

    # Unknown character handling
    unknown_id = tokenizer.token_to_id["<UNK>"]
    unknown_encoded = tokenizer.encode("hello 🐉")

    assert unknown_id in unknown_encoded
    assert tokenizer.decode(unknown_encoded).endswith("<UNK>")

    print("Unknown token test passed!")

    # Save and load
    with tempfile.TemporaryDirectory() as temp_dir:
        save_path = Path(temp_dir) / "bpe_tokenizer.json"

        tokenizer.save(save_path)
        loaded = BPETokenizer.load(save_path)

        assert loaded.token_to_id == tokenizer.token_to_id
        assert loaded.merges == tokenizer.merges

        original_ids = tokenizer.encode(sample)
        loaded_ids = loaded.encode(sample)

        assert original_ids == loaded_ids
        assert loaded.decode(loaded_ids) == sample

    print("Save and load tests passed!")

    # Invalid configuration
    try:
        BPETokenizer(num_merges=-1)
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass

    print("Configuration validation passed!")
    print("\nAll BPE tokenizer tests passed!")


if __name__ == "__main__":
    run_tests()