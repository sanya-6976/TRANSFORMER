
import pytest

from tasks.tokenizer.base_tokenizer import BaseTokenizer


class DummyTokenizer(BaseTokenizer):
    """Minimal implementation used to test the abstract base class."""

    @property
    def vocab_size(self):
        return 10

    def train(self, text):
        return self

    def encode(self, text):
        return [1, 2, 3]

    def decode(self, token_ids):
        return "hello"

    def save(self, path):
        return None

    @classmethod
    def load(cls, path):
        return cls()


def test_dummy_tokenizer_implementation():
    """A concrete tokenizer should implement the base interface."""
    tokenizer = DummyTokenizer()

    assert tokenizer.vocab_size == 10
    assert tokenizer.encode("hello") == [1, 2, 3]
    assert tokenizer.decode([1, 2, 3]) == "hello"


def test_validate_valid_text():
    """Non-empty strings should pass text validation."""
    assert BaseTokenizer.validate_text("Hello GPT!") is True


def test_validate_empty_text():
    """Empty strings should be rejected."""
    with pytest.raises(ValueError):
        BaseTokenizer.validate_text("")


def test_validate_non_string_text():
    """Non-string inputs should be rejected."""
    with pytest.raises(TypeError):
        BaseTokenizer.validate_text(123)


def test_validate_valid_token_ids():
    """Lists and tuples containing integers should pass validation."""
    assert BaseTokenizer.validate_token_ids([1, 2, 3]) is True
    assert BaseTokenizer.validate_token_ids((1, 2, 3)) is True


def test_validate_invalid_token_id_type():
    """A token ID that is not an integer should be rejected."""
    with pytest.raises(TypeError):
        BaseTokenizer.validate_token_ids([1, "two", 3])


@pytest.mark.parametrize("bad_token_ids", [[True], [False], [1, True, 2]])
def test_validate_rejects_boolean_token_ids(bad_token_ids):
    """Booleans must not be accepted as integer token IDs."""
    with pytest.raises(TypeError, match="integer"):
        BaseTokenizer.validate_token_ids(bad_token_ids)


def test_validate_invalid_token_ids_container():
    """Token IDs must be supplied as a list or tuple."""
    with pytest.raises(TypeError):
        BaseTokenizer.validate_token_ids("123")


def test_base_tokenizer_cannot_be_instantiated():
    """The abstract base class must not be instantiated directly."""
    with pytest.raises(TypeError):
        BaseTokenizer()
