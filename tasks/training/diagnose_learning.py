
import torch

from tasks.data.batch_loader import get_batch
from tasks.data.prepare_bpe_data import prepare_bpe_data
from tasks.model.gpt_model import GPTModel
from tasks.model.language_model_loss import LanguageModelLoss
from tasks.training.reproducibility import seed_everything


def main():
    reproducibility = seed_everything(42)

    # 1. Configuration
    batch_size = 2
    block_size = 64
    embedding_dim = 128
    num_heads = 4
    num_layers = 6
    learning_rate = 3e-4
    diagnostic_steps = 20

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 55)
    print("CONTROLLED GPT LEARNING DIAGNOSTIC")
    print("=" * 55)

    print("Device:", device)
    print("Reproducibility metadata:", reproducibility)

    # 2. Prepare BPE data
    train_data, _, tokenizer = prepare_bpe_data()

    vocab_size = tokenizer.vocab_size

    # 3. Sample ONE fixed batch.
    # We will reuse this exact batch for every update.
    x, y = get_batch(
        data=train_data,
        batch_size=batch_size,
        block_size=block_size,
        device=device
    )

    print("\nInput shape:", x.shape)
    print("Target shape:", y.shape)

    # 4. Initialize a fresh GPT model
    model = GPTModel(
        vocab_size=vocab_size,
        max_seq_len=block_size,
        embedding_dim=embedding_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        expansion_factor=4,
        dropout=0.0,
        tie_weights=True
    ).to(device)

    loss_function = LanguageModelLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate
    )

    # 5. Measure initial loss
    model.eval()

    with torch.no_grad():
        initial_logits = model(x)
        initial_loss = loss_function(
            initial_logits,
            y
        ).item()

    print("\nInitial fixed-batch loss:", initial_loss)

    # 6. Train repeatedly on the SAME batch
    model.train()

    for step in range(diagnostic_steps):

        optimizer.zero_grad(set_to_none=True)

        logits = model(x)

        loss = loss_function(logits, y)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        print(
            f"Update {step + 1:02d}/{diagnostic_steps} "
            f"| Loss: {loss.item():.4f}"
        )

    # 7. Measure final loss
    model.eval()

    with torch.no_grad():
        final_logits = model(x)
        final_loss = loss_function(
            final_logits,
            y
        ).item()

    # 8. Compare results
    reduction = initial_loss - final_loss

    print("\n" + "=" * 55)
    print("DIAGNOSTIC RESULTS")
    print("=" * 55)

    print(f"Initial loss: {initial_loss:.6f}")
    print(f"Final loss:   {final_loss:.6f}")
    print(f"Loss reduction: {reduction:.6f}")

    if reduction > 0:
        percentage = (reduction / initial_loss) * 100

        print(f"Percentage reduction: {percentage:.2f}%")
        print("\nRESULT: Model learned from the fixed batch.")

    else:
        print("\nRESULT: Loss did not decrease.")
        print("Further investigation is required.")


if __name__ == "__main__":
    main()
