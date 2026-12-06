

from pathlib import Path

import torch

from tasks.model.generate_text import load_model_and_tokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_next_token_probabilities():

    print("\nLoading trained model...")

    model, tokenizer, device, config = (
        load_model_and_tokenizer()
    )

    prompt = "ROMEO: What light through yonder window breaks?"

    # Convert prompt into token IDs.
    prompt_ids = tokenizer.encode(prompt)

    input_ids = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=device
    )

    print("\nPROMPT")
    print(prompt)

    print("\nPROMPT TOKEN IDS")
    print(prompt_ids)

    # Run one forward pass without calculating gradients.
    model.eval()

    with torch.no_grad():

        logits = model(input_ids)

        # Only the final position predicts the next token.
        next_token_logits = logits[0, -1, :]

        # Convert logits into probabilities.
        probabilities = torch.softmax(
            next_token_logits,
            dim=-1
        )

        # Retrieve the 10 most probable tokens.
        top_probabilities, top_indices = torch.topk(
            probabilities,
            k=10
        )

    print("\n" + "=" * 65)
    print("TOP 10 NEXT-TOKEN PREDICTIONS")
    print("=" * 65)

    for rank, (token_id, probability) in enumerate(
        zip(
            top_indices.tolist(),
            top_probabilities.tolist()
        ),
        start=1
    ):

        token = tokenizer.id_to_token[token_id]

        print(
            f"{rank:2}. "
            f"ID={token_id:3} | "
            f"TOKEN={repr(token):20} | "
            f"PROBABILITY={probability:.6f} "
            f"({probability * 100:.2f}%)"
        )

    print("\nSPACE TOKEN ANALYSIS")

    space_token_id = tokenizer.token_to_id.get(" ")

    if space_token_id is not None:

        space_probability = probabilities[
            space_token_id
        ].item()

        print(f"Space token ID: {space_token_id}")
        print(
            f"Space probability: "
            f"{space_probability:.6f}"
        )
        print(
            f"Space probability percentage: "
            f"{space_probability * 100:.2f}%"
        )

    else:
        print("Standalone space token was not found.")

    print("\n" + "=" * 65)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 65)


if __name__ == "__main__":
    test_next_token_probabilities()
