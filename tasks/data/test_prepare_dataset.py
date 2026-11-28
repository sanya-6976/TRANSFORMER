
import tempfile
from pathlib import Path

from tasks.data.prepare_dataset import prepare_dataset


def run_tests():

    with tempfile.TemporaryDirectory() as temp_dir:

        root = Path(temp_dir)

        input_path = root / "sample.txt"
        output_dir = root / "processed"

        original_text = "ABCDEFGHIJ"

        input_path.write_text(
            original_text,
            encoding="utf-8"
        )

        train_text, val_text = prepare_dataset(
            input_path=input_path,
            output_dir=output_dir,
            train_ratio=0.80
        )

        assert train_text == "ABCDEFGH"
        assert val_text == "IJ"

        assert train_text + val_text == original_text

        assert (output_dir / "train.txt").exists()
        assert (output_dir / "validation.txt").exists()

        print("Dataset splitting test passed!")
        print("Data preservation test passed!")
        print("Output file creation test passed!")

        try:
            prepare_dataset(
                input_path=input_path,
                output_dir=output_dir,
                train_ratio=1.5
            )
            raise AssertionError("Expected ValueError")

        except ValueError:
            print("Invalid split ratio test passed!")

    print("\nAll dataset preparation tests passed!")


if __name__ == "__main__":
    run_tests()
