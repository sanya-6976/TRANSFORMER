
import pytest

from tasks.tokenizer.character_tokenizer import CharacterTokenizer


def test_character_tokenizer_training_and_vocabulary():
    """Training should create a vocabulary containing special tokens."""
    tokenizer = CharacterTokenizer()
    result = tokenizer.train("hello world")

    assert result is tokenizer
    assert tokenizer.vocab_size > 4


def test_character_tokenizer_special_token_ids():
    """Special tokens should occupy the first four vocabulary IDs."""
    tokenizer = CharacterTokenizer()
    tokenizer.train("hello world")

    assert tokenizer.token_to_id["<PAD>"] == 0
    assert tokenizer.token_to_id["<UNK>"] == 1
    assert tokenizer.token_to_id["<BOS>"] == 2
    assert tokenizer.token_to_id["<EOS>"] == 3


def test_character_tokenizer_encoding_and_decoding():
    """Encoding and decoding should preserve the original text."""
    tokenizer = CharacterTokenizer()
    tokenizer.train("hello world")

    encoded = tokenizer.encode("hello")

    assert len(encoded) == 5
    assert all(isinstance(token_id, int) for token_id in encoded)
    assert tokenizer.decode(encoded) == "hello"


def test_character_tokenizer_unknown_character():
    """Unknown characters should be represented by the UNK token."""
    tokenizer = CharacterTokenizer()
    tokenizer.train("hello world")

    encoded = tokenizer.encode("hello!")

    assert encoded[-1] == tokenizer.token_to_id["<UNK>"]


def test_character_tokenizer_empty_encoding():
    """An empty input should encode to an empty sequence."""
    tokenizer = CharacterTokenizer()
    tokenizer.train("hello world")

    assert tokenizer.encode("") == []


def test_character_tokenizer_save_and_load(tmp_path):
    """Saving and loading should preserve the vocabulary and behavior."""
    tokenizer = CharacterTokenizer()
    tokenizer.train("hello world")

    save_path = tmp_path / "character_tokenizer.json"
    tokenizer.save(save_path)

    loaded_tokenizer = CharacterTokenizer.load(save_path)

    assert loaded_tokenizer.vocab_size == tokenizer.vocab_size
    assert loaded_tokenizer.token_to_id == tokenizer.token_to_id

    encoded = loaded_tokenizer.encode("hello world")
    assert loaded_tokenizer.decode(encoded) == "hello world"


def test_character_tokenizer_invalid_token_ids():
    """Decoding should reject token IDs that are not integers."""
    tokenizer = CharacterTokenizer()
    tokenizer.train("hello world")

    with pytest.raises(TypeError):
        tokenizer.decode([1, "two", 3])


def test_character_tokenizer_unknown_token_id():
    """Decoding should reject IDs absent from the vocabulary."""
    tokenizer = CharacterTokenizer()
    tokenizer.train("hello world")

    with pytest.raises(ValueError):
        tokenizer.decode([999999])
