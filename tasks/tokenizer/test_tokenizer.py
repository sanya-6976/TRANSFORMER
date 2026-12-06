
import pytest

from tasks.tokenizer.character_tokenizer import CharacterTokenizer


def test_tokenizer_initialization():
    """A new tokenizer should start with an empty vocabulary."""
    tokenizer = CharacterTokenizer()

    assert tokenizer.vocab_size == 0
    assert tokenizer.token_to_id == {}
    assert tokenizer.id_to_token == {}


def test_tokenizer_training():
    """Training should build a vocabulary from the input text."""
    tokenizer = CharacterTokenizer()
    result = tokenizer.train("hello world")

    assert result is tokenizer
    assert tokenizer.vocab_size > 4


def test_special_token_ids():
    """Special tokens should occupy the first four vocabulary IDs."""
    tokenizer = CharacterTokenizer()
    tokenizer.train("hello world")

    assert tokenizer.token_to_id["<PAD>"] == 0
    assert tokenizer.token_to_id["<UNK>"] == 1
    assert tokenizer.token_to_id["<BOS>"] == 2
    assert tokenizer.token_to_id["<EOS>"] == 3


def test_encoding():
    """Encoding should convert each character into an integer ID."""
    tokenizer = CharacterTokenizer()
    tokenizer.train("hello world")

    encoded = tokenizer.encode("hello")

    assert len(encoded) == 5
    assert all(isinstance(token_id, int) for token_id in encoded)


def test_decoding():
    """Decoding should reconstruct the original text."""
    tokenizer = CharacterTokenizer()
    tokenizer.train("hello world")

    encoded = tokenizer.encode("hello")

    assert tokenizer.decode(encoded) == "hello"


def test_unknown_character():
    """Characters outside the vocabulary should map to UNK."""
    tokenizer = CharacterTokenizer()
    tokenizer.train("hello world")

    encoded = tokenizer.encode("hello!")

    assert encoded[-1] == tokenizer.token_to_id["<UNK>"]


def test_empty_encoding():
    """Encoding an empty string should return an empty list."""
    tokenizer = CharacterTokenizer()
    tokenizer.train("hello world")

    assert tokenizer.encode("") == []


def test_encoding_before_training():
    """Encoding should fail when the tokenizer has not been trained."""
    tokenizer = CharacterTokenizer()

    with pytest.raises(RuntimeError):
        tokenizer.encode("hello")


def test_training_with_empty_text():
    """Training on empty text should be rejected."""
    tokenizer = CharacterTokenizer()

    with pytest.raises(ValueError):
        tokenizer.train("")


def test_encoding_non_string():
    """Encoding should reject inputs that are not strings."""
    tokenizer = CharacterTokenizer()
    tokenizer.train("hello world")

    with pytest.raises(TypeError):
        tokenizer.encode(123)


def test_save_and_load(tmp_path):
    """Saving and loading should preserve the vocabulary and behavior."""
    tokenizer = CharacterTokenizer()
    tokenizer.train("hello world")

    save_path = tmp_path / "character_tokenizer.json"
    tokenizer.save(save_path)

    loaded_tokenizer = CharacterTokenizer.load(save_path)

    assert loaded_tokenizer.vocab_size == tokenizer.vocab_size
    assert loaded_tokenizer.token_to_id == tokenizer.token_to_id
    assert loaded_tokenizer.id_to_token == tokenizer.id_to_token

    encoded = loaded_tokenizer.encode("hello world")

    assert loaded_tokenizer.decode(encoded) == "hello world"


def test_save_before_training():
    """Saving an untrained tokenizer should raise an error."""
    tokenizer = CharacterTokenizer()

    with pytest.raises(RuntimeError):
        tokenizer.save("temporary_tokenizer.json")
