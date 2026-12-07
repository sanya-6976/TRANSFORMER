
from abc import ABC, abstractmethod
from typing import ClassVar


class BaseTokenizer(ABC):
    """
    Common interface for all tokenizer implementations.
    """

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    BOS_TOKEN = "<BOS>"
    EOS_TOKEN = "<EOS>"

    SPECIAL_TOKENS: ClassVar[list[str]] = [
        PAD_TOKEN,
        UNK_TOKEN,
        BOS_TOKEN,
        EOS_TOKEN,
    ]

    @property
    @abstractmethod
    def vocab_size(self):
        """Return the total number of vocabulary tokens."""
        ...

    @abstractmethod
    def train(self, text):
        """Learn a vocabulary from training text."""
        ...

    @abstractmethod
    def encode(self, text):
        """Convert text into a list of token IDs."""
        ...

    @abstractmethod
    def decode(self, token_ids):
        """Convert token IDs back into text."""
        ...

    @abstractmethod
    def save(self, path):
        """Save tokenizer information to disk."""
        ...

    @classmethod
    @abstractmethod
    def load(cls, path):
        """Load a saved tokenizer and return its instance."""
        ...

    @staticmethod
    def validate_text(text):
        if not isinstance(text, str):
            raise TypeError("Input text must be a string")
        if not text:
            raise ValueError("Input text cannot be empty")
        return True

    @staticmethod
    def validate_token_ids(token_ids):
        if not isinstance(token_ids, (list, tuple)):
            raise TypeError("token_ids must be a list or tuple")

        for token_id in token_ids:
            if not isinstance(token_id, int) or isinstance(token_id, bool):
                raise TypeError("Every token ID must be an integer")

        return True
