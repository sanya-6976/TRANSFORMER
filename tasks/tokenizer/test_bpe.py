
import pytest

from tasks.tokenizer.bpe_tokenizer import BPETokenizer


@pytest.fixture
def trained_tokenizer():
    """Create a trained BPE tokenizer for reusable tests."""
    training_text = (
        "Hello, world! How are you?\n"
        "hello hello hello "
        "world world "
        "hello world\n"
        "Shakespeare speaks!"
    )

    tokenizer = BPETokenizer(num_merges=20)
    tokenizer.train(training_text)

    return tokenizer


def test_bpe_vocabulary_training(trained_tokenizer):
    """Training should construct a non-empty vocabulary."""
    assert trained_tokenizer.vocab_size > 4
    assert len(trained_tokenizer.merges) > 0


def test_bpe_special_token_ids(trained_tokenizer):
    """Special tokens should occupy the first four vocabulary IDs."""
    assert trained_tokenizer.token_to_id["<PAD>"] == 0
    assert trained_tokenizer.token_to_id["<UNK>"] == 1
    assert trained_tokenizer.token_to_id["<BOS>"] == 2
    assert trained_tokenizer.token_to_id["<EOS>"] == 3


def test_bpe_round_trip_preserves_whitespace_and_punctuation(
    trained_tokenizer,
):
    """Encoding and decoding should preserve the original text exactly."""
    sample = "Hello, world!\n\nHow are you?"

    encoded = trained_tokenizer.encode(sample)
    decoded = trained_tokenizer.decode(encoded)

    assert decoded == sample


@pytest.mark.parametrize("special_token", BPETokenizer.SPECIAL_TOKENS)
def test_bpe_round_trip_preserves_literal_special_tokens(special_token):
    sample = f"{special_token} {special_token}"
    tokenizer = BPETokenizer(num_merges=100)
    tokenizer.train(sample)

    encoded = tokenizer.encode(sample)
    special_token_ids = {
        tokenizer.token_to_id[token]
        for token in tokenizer.SPECIAL_TOKENS
    }

    assert not special_token_ids.intersection(encoded)
    assert tokenizer.decode(encoded) == sample


def test_bpe_word_boundary_handling(trained_tokenizer):
    """Word boundaries should survive encoding and decoding."""
    sample = "hello world"

    assert trained_tokenizer.decode(
        trained_tokenizer.encode(sample)
    ) == sample


def test_bpe_unknown_character_handling(trained_tokenizer):
    """Unknown characters should map to the UNK token."""
    unknown_id = trained_tokenizer.token_to_id["<UNK>"]

    encoded = trained_tokenizer.encode("hello 🐉")

    assert unknown_id in encoded
    assert trained_tokenizer.decode(encoded).endswith("<UNK>")


def test_bpe_save_and_load(trained_tokenizer, tmp_path):
    """Saving and loading should preserve merges and encoding behavior."""
    sample = "Hello, world!\n\nHow are you?"

    save_path = tmp_path / "bpe_tokenizer.json"
    trained_tokenizer.save(save_path)

    loaded = BPETokenizer.load(save_path)

    assert loaded.num_merges == trained_tokenizer.num_merges
    assert loaded.token_to_id == trained_tokenizer.token_to_id
    assert loaded.merges == trained_tokenizer.merges

    original_ids = trained_tokenizer.encode(sample)
    loaded_ids = loaded.encode(sample)

    assert original_ids == loaded_ids
    assert loaded.decode(loaded_ids) == sample


def test_bpe_rejects_negative_merge_count():
    """A negative number of merges should be rejected."""
    with pytest.raises(ValueError):
        BPETokenizer(num_merges=-1)


def test_bpe_rejects_non_integer_merge_count():
    """Merge count must be an integer, not a string or boolean."""
    with pytest.raises(TypeError):
        BPETokenizer(num_merges="20")

    with pytest.raises(TypeError):
        BPETokenizer(num_merges=True)


def test_bpe_empty_encoding(trained_tokenizer):
    """An empty string should encode to an empty sequence."""
    assert trained_tokenizer.encode("") == []


def test_bpe_encoding_before_training():
    """Encoding should fail before training or loading."""
    tokenizer = BPETokenizer()

    with pytest.raises(RuntimeError):
        tokenizer.encode("hello")


@pytest.mark.parametrize("bad_token_id", [True, False])
def test_bpe_decode_rejects_boolean_token_ids(trained_tokenizer, bad_token_id):
    with pytest.raises(TypeError, match="integer"):
        trained_tokenizer.decode([bad_token_id])


@pytest.mark.parametrize("bad_token_id", [-1, 999999])
def test_bpe_decode_rejects_out_of_range_token_ids(
    trained_tokenizer,
    bad_token_id,
):
    with pytest.raises(ValueError, match="Unknown token ID"):
        trained_tokenizer.decode([bad_token_id])


def test_bpe_memoized_encode_matches_unmemoized_and_refreshes_on_retrain():
    tok = BPETokenizer(num_merges=30)
    corpus = "hello hello world! world? hello-world\n  hello   world\n"
    tok.train(corpus)

    first = tok.encode(corpus)
    second = tok.encode(corpus)
    assert first == second
    assert tok.decode(first) == corpus

    # Mutating merges or retraining must invalidate the word cache cleanly.
    tok.train("completely different text with new words completely")
    retrained = tok.encode("completely different")
    assert tok.decode(retrained) == "completely different"
