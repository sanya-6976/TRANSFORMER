
import json
import re
from collections import Counter
from itertools import pairwise
from pathlib import Path

from tasks.tokenizer.base_tokenizer import BaseTokenizer


class BPETokenizer(BaseTokenizer):

    def __init__(self, num_merges=500):
        if not isinstance(num_merges, int) or isinstance(num_merges, bool):
            raise TypeError("num_merges must be an integer")

        if num_merges < 0:
            raise ValueError("num_merges cannot be negative")

        self.num_merges = num_merges
        self.merges = []
        self.token_to_id = {}
        self.id_to_token = {}
        self._encode_cache = {}
        self._cached_merges_snapshot = None
        self._merge_ranks = {}

    @property
    def vocab_size(self):
        return len(self.token_to_id)

    def split_text(self, text):
        """
        Split text into whitespace runs and non-whitespace words.
        This preserves every original character.
        """
        return re.findall(r"\s+|\S+", text)

    def merge_pair(self, tokens, pair):
        merged = []
        i = 0

        while i < len(tokens):

            if (
                i < len(tokens) - 1
                and (tokens[i], tokens[i + 1]) == pair
            ):
                merged.append(tokens[i] + tokens[i + 1])
                i += 2

            else:
                merged.append(tokens[i])
                i += 1

        return merged

    def train(self, text):
        self.validate_text(text)

        # Count repeated words to avoid processing every occurrence
        word_counts = Counter(
            unit
            for unit in self.split_text(text)
            if not unit.isspace()
        )

        # Represent each unique word as characters
        sequences = {
            word: list(word)
            for word in word_counts
        }

        self.merges = []
        self._encode_cache.clear()
        self._cached_merges_snapshot = None
        self._merge_ranks = {}

        for step in range(self.num_merges):

            pair_counts = Counter()

            # Count pairs, considering word frequency
            for word, tokens in sequences.items():

                for pair in pairwise(tokens):
                    pair_counts[pair] += word_counts[word]

            if not pair_counts:
                break

            best_pair, frequency = pair_counts.most_common(1)[0]

            if frequency < 2:
                break

            self.merges.append(best_pair)

            # Apply the merge to every unique word
            for word, tokens in sequences.items():
                sequences[word] = self.merge_pair(
                    tokens,
                    best_pair
                )

            print(
                f"Merge {step + 1}: "
                f"{best_pair} -> "
                f"{best_pair[0] + best_pair[1]} "
                f"(frequency: {frequency})"
            )

        # Build vocabulary from special tokens and characters
        characters = sorted(set(text))

        vocabulary = list(self.SPECIAL_TOKENS) + characters

        # Add every learned merged token
        for left, right in self.merges:
            merged_token = left + right

            if merged_token not in vocabulary:
                vocabulary.append(merged_token)

        self.token_to_id = {
            token: index
            for index, token in enumerate(vocabulary)
        }

        self.id_to_token = {
            index: token
            for token, index in self.token_to_id.items()
        }

        return self

    def _refresh_encode_cache(self):
        if self._cached_merges_snapshot != self.merges:
            self._encode_cache.clear()
            self._cached_merges_snapshot = list(self.merges)
            special_tokens = set(self.SPECIAL_TOKENS)
            self._merge_ranks = {}
            for rank, pair in enumerate(self.merges):
                if pair[0] + pair[1] in special_tokens:
                    continue
                if pair not in self._merge_ranks:
                    self._merge_ranks[pair] = rank

    def _encode_word(self, unit):
        cached = self._encode_cache.get(unit)
        if cached is not None:
            return cached

        tokens = list(unit)
        merge_ranks = self._merge_ranks
        while len(tokens) > 1:
            best_pair = None
            best_rank = None
            for pair in pairwise(tokens):
                rank = merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            tokens = self.merge_pair(tokens, best_pair)

        result = tuple(tokens)
        self._encode_cache[unit] = result
        return result

    def encode(self, text):
        if not isinstance(text, str):
            raise TypeError("Input text must be a string")

        if not self.token_to_id:
            raise RuntimeError("Train or load the tokenizer first")

        self._refresh_encode_cache()

        encoded_tokens = []

        for unit in self.split_text(text):

            # Preserve whitespace without merging it
            if unit.isspace():
                encoded_tokens.extend(unit)
            else:
                encoded_tokens.extend(self._encode_word(unit))

        unknown_id = self.token_to_id[self.UNK_TOKEN]

        return [
            self.token_to_id.get(token, unknown_id)
            for token in encoded_tokens
        ]

    def decode(self, token_ids, skip_special_tokens=True):
        self.validate_token_ids(token_ids)

        if not self.id_to_token:
            raise RuntimeError("Train or load the tokenizer first")

        decoded_tokens = []

        for token_id in token_ids:

            if token_id not in self.id_to_token:
                raise ValueError(f"Unknown token ID: {token_id}")

            token = self.id_to_token[token_id]

            if skip_special_tokens and token in {
                self.PAD_TOKEN,
                self.BOS_TOKEN,
                self.EOS_TOKEN
            }:
                continue

            decoded_tokens.append(token)

        return "".join(decoded_tokens)

    def save(self, path):
        if not self.token_to_id:
            raise RuntimeError("Train the tokenizer before saving")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        tokenizer_data = {
            "num_merges": self.num_merges,
            "merges": self.merges,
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
            data = json.load(file)

        tokenizer = cls(
            num_merges=data["num_merges"]
        )

        tokenizer.merges = [
            tuple(pair)
            for pair in data["merges"]
        ]

        tokenizer.token_to_id = {
            token: int(token_id)
            for token, token_id in data["token_to_id"].items()
        }

        tokenizer.id_to_token = {
            token_id: token
            for token, token_id in tokenizer.token_to_id.items()
        }

        return tokenizer
