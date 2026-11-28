
import tempfile
from pathlib import Path

from tasks.tokenizer.character_tokenizer import CharacterTokenizer


def run_tests():

    tokenizer = CharacterTokenizer()

    # Test training
    tokenizer.train("hello world")

    assert tokenizer.vocab_size > 4
    print("Vocabulary training passed!")

    # Test special token IDs
    assert tokenizer.token_to_id["<PAD>"] == 0
    assert tokenizer.token_to_id["<UNK>"] == 1
    assert tokenizer.token_to_id["<BOS>"] == 2
    assert tokenizer.token_to_id["<EOS>"] == 3
    print("Special token tests passed!")

    # Test encoding
    encoded = tokenizer.encode("hello")

    assert len(encoded) == 5
    assert all(isinstance(token_id, int) for token_id in encoded)
    print("Encoding test passed!")

    # Test decoding
    decoded = tokenizer.decode(encoded)

    assert decoded == "hello"
    print("Decoding test passed!")

    # Test unknown character
    unknown_encoded = tokenizer.encode("hello!")

    assert unknown_encoded[-1] == tokenizer.token_to_id["<UNK>"]
    print("Unknown token test passed!")

    # Test empty input
    assert tokenizer.encode("") == []
    print("Empty input test passed!")

    # Test save and load
    with tempfile.TemporaryDirectory() as temp_dir:

        save_path = Path(temp_dir) / "character_tokenizer.json"

        tokenizer.save(save_path)

        loaded_tokenizer = CharacterTokenizer.load(save_path)

        assert loaded_tokenizer.vocab_size == tokenizer.vocab_size
        assert loaded_tokenizer.token_to_id == tokenizer.token_to_id

        assert loaded_tokenizer.decode(
            loaded_tokenizer.encode("hello world")
        ) == "hello world"

    print("Save and load tests passed!")

    print("\nAll CharacterTokenizer tests passed!")


if __name__ == "__main__":
    run_tests()
