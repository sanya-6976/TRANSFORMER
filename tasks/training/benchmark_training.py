import time

import torch

from tasks.data.batch_loader import get_batch
from tasks.data.prepare_bpe_data import prepare_bpe_data
from tasks.model.gpt_model import GPTModel
from tasks.model.language_model_loss import LanguageModelLoss
from tasks.training.reproducibility import seed_everything


def main():
    reproducibility = seed_everything(42)

    # Configuration: same architecture as our training script.
    batch_size = 2
    block_size = 64
    embedding_dim = 128
    num_heads = 4
    num_layers = 6
    learning_rate = 3e-4

    device = torch.device("cpu")

    print("=" * 55)
    print("GPT CPU TRAINING BENCHMARK")
    print("=" * 55)

    print("Device:", device)
    print("CPU threads:", torch.get_num_threads())
    print("Reproducibility metadata:", reproducibility)

    # Load BPE training data.
    train_data, _, tokenizer = prepare_bpe_data()

    vocab_size = tokenizer.vocab_size

    # Prepare one fixed batch.
    x, y = get_batch(
        data=train_data,
        batch_size=batch_size,
        block_size=block_size,
        device=device
    )

    # Initialize a fresh GPT model.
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

    print("\nModel parameters:", sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    ))

    print("Batch shape:", tuple(x.shape))

    def training_update():

        optimizer.zero_grad(set_to_none=True)

        logits = model(x)
        loss = loss_function(logits, y)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        return loss.item()

    # Warm-up updates are excluded from timing.
    print("\nRunning 2 warm-up updates...")

    model.train()

    for _ in range(2):
        training_update()

    # Measure 10 actual training updates.
    print("\nMeasuring 10 training updates...")

    durations = []

    for step in range(10):

        start = time.perf_counter()

        loss = training_update()

        elapsed = time.perf_counter() - start

        durations.append(elapsed)

        print(
            f"Update {step + 1:02d}/10 "
            f"| Loss: {loss:.4f} "
            f"| Time: {elapsed:.3f} seconds"
        )

    average_time = sum(durations) / len(durations)
    total_time = sum(durations)

    print("\n" + "=" * 55)
    print("BENCHMARK RESULTS")
    print("=" * 55)

    print(f"Average update time: {average_time:.3f} seconds")
    print(f"Total measured time: {total_time:.3f} seconds")

    for steps in (100, 500, 1000):
        estimate = average_time * steps

        print(
            f"Estimated {steps} updates: "
            f"{estimate / 60:.2f} minutes"
        )

    print("\nBenchmark completed.")
    print("No checkpoint files were modified.")


if __name__ == "__main__":
    main()