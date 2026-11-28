
import json
from pathlib import Path

from tasks.tokenizer.base_tokenizer import BaseTokenizer


class CharacterTokenizer(BaseTokenizer):

    def __init__(self):
        self.token_to_id = {}
        self.id_to_token = {}

    @property
    def vocab_size(self):
        return len(self.token_to_id)

    def train(self, text):
        self.validate_text(text)

        # Collect every unique character
        characters = sorted(set(text))

        # Add special tokens first
        vocabulary = self.SPECIAL_TOKENS + characters

        # Create token-to-ID mapping
        self.token_to_id = {
            token: index
            for index, token in enumerate(vocabulary)
        }

        # Create ID-to-token mapping
        self.id_to_token = {
            index: token
            for token, index in self.token_to_id.items()
        }

        return self

    def encode(self, text):
        if not isinstance(text, str):
            raise TypeError("Input text must be a string")

        # Convert each character into its token ID
        unknown_id = self.token_to_id.get(self.UNK_TOKEN)

        if unknown_id is None:
            raise RuntimeError("Tokenizer must be trained first")

        return [
            self.token_to_id.get(character, unknown_id)
            for character in text
        ]

    def decode(self, token_ids, skip_special_tokens=True):
        self.validate_token_ids(token_ids)

        if not self.id_to_token:
            raise RuntimeError("Tokenizer must be trained or loaded first")

        special_tokens = set(self.SPECIAL_TOKENS)
        decoded_characters = []

        for token_id in token_ids:

            if token_id not in self.id_to_token:
                raise ValueError(f"Unknown token ID: {token_id}")

            token = self.id_to_token[token_id]

            if skip_special_tokens and token in special_tokens:
                continue

            decoded_characters.append(token)

        return "".join(decoded_characters)

    def save(self, path):
        if not self.token_to_id:
            raise RuntimeError("Train the tokenizer before saving")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        tokenizer_data = {
            "token_to_id": self.token_to_id
        }

        with path.open("w", encoding="utf-8") as file:
            json.dump(
                tokenizer_data,
                file,
                ensure_ascii=False,
                indent=4
            )

    @classmethod
    def load(cls, path):
        path = Path(path)

        with path.open("r", encoding="utf-8") as file:
            tokenizer_data = json.load(file)

        tokenizer = cls()

        tokenizer.token_to_id = {
            token: int(token_id)
            for token, token_id in tokenizer_data["token_to_id"].items()
        }

        tokenizer.id_to_token = {
            token_id: token
            for token, token_id in tokenizer.token_to_id.items()
        }

        return tokenizer
