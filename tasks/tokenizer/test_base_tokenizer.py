
from tasks.tokenizer.base_tokenizer import BaseTokenizer


class DummyTokenizer(BaseTokenizer):

    @property
    def vocab_size(self):
        return 10

    def train(self, text):
        return None

    def encode(self, text):
        return [1, 2, 3]

    def decode(self, token_ids):
        return "hello"

    def save(self, path):
        return None

    @classmethod
    def load(cls, path):
        return cls()


def run_tests():
    tokenizer = DummyTokenizer()

    assert tokenizer.vocab_size == 10
    assert tokenizer.encode("hello") == [1, 2, 3]
    assert tokenizer.decode([1, 2, 3]) == "hello"

    assert tokenizer.validate_text("Hello GPT!")
    assert tokenizer.validate_token_ids([1, 2, 3])

    try:
        tokenizer.validate_text("")
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass

    try:
        tokenizer.validate_token_ids([1, "two", 3])
        raise AssertionError("Expected TypeError")
    except TypeError:
        pass

    try:
        BaseTokenizer()
        raise AssertionError("Expected TypeError")
    except TypeError:
        pass

    print("Vocabulary test passed!")
    print("Encoding test passed!")
    print("Decoding test passed!")
    print("Validation tests passed!")
    print("Abstract class test passed!")

    print("\nAll Base Tokenizer tests passed!")


if __name__ == "__main__":
    run_tests()
