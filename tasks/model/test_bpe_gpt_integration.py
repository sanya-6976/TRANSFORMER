import torch

from tasks.data.batch_loader import get_batch
from tasks.data.prepare_bpe_data import prepare_bpe_data
from tasks.model.gpt_model import GPTModel
from tasks.model.language_model_loss import LanguageModelLoss

def main():

    torch.manual_seed(42)

    # 1. Configuration
    batch_size = 4
    block_size = 64
    vocab_size = 569

    embedding_dim = 128
    num_heads = 4
    num_layers = 6
    expansion_factor = 4
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("BPE-GPT INTEGRATION TEST")
    print("-" * 45)
    print("Device:", device)

    # 2. Prepare BPE datasets
    train_data, val_data, tokenizer = prepare_bpe_data()

    assert tokenizer.vocab_size == vocab_size

    print("\nBPE tokenizer verification passed!")

     # 3. Sample a training batch
    x, y = get_batch(
        data=train_data,
        batch_size=batch_size,
        block_size=block_size,
        device=device
    )

    assert x.shape == (batch_size, block_size)
    assert y.shape == (batch_size, block_size)

    assert x.min().item() >= 0
    assert x.max().item() < vocab_size
    assert y.min().item() >= 0
    assert y.max().item() < vocab_size

    print("Input batch shape:", x.shape)
    print("Target batch shape:", y.shape)
    print("BPE token ID verification passed!")

    # 4. Initialize GPT using BPE vocabulary
    model = GPTModel(
        vocab_size=vocab_size,
        max_seq_len=block_size,
        embedding_dim=embedding_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        expansion_factor=expansion_factor,
        dropout=0.0,
        tie_weights=True
    ).to(device)

    print("\nGPT model initialized!")

    # 5. Verify weight tying
    input_weight = (
        model.input_embedding.token_embedding.embedding.weight
    )

    output_weight = (
        model.language_model_head.projection.weight
    )

    assert input_weight is output_weight

    print("Weight tying verification passed!")

    # 6. Forward pass
    model.train()

    logits = model(x)

    print("\nLOGITS DIAGNOSTICS")
    print("Minimum:", logits.min().item())
    print("Maximum:", logits.max().item())
    print("Mean:", logits.mean().item())
    print("Standard deviation:", logits.std().item())
    print("Maximum absolute value:", logits.abs().max().item())

    expected_shape = (
        batch_size,
        block_size,
        vocab_size
    )

    print("GPT output shape:", logits.shape)

    assert logits.shape == expected_shape
    assert torch.isfinite(logits).all()

    print("Forward pass verification passed!")

    # 7. Calculate loss
    loss_function = LanguageModelLoss()

    loss = loss_function(logits, y)

    print("Initial batch loss:", loss.item())

    assert torch.isfinite(loss)
    assert loss.item() > 0

    print("Loss calculation verification passed!")

    # 8. Backpropagation
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4
    )

    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    for name, parameter in model.named_parameters():

        if parameter.requires_grad:

            assert parameter.grad is not None, (
                f"Missing gradient: {name}"
            )

            assert torch.isfinite(parameter.grad).all(), (
                f"Invalid gradient: {name}"
            )

    print("Backpropagation verification passed!")

    # 9. One optimizer update
    optimizer.step()

    print("Optimizer step completed!")

    # 10. Parameter count
    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("Total trainable parameters:", total_parameters)

    print("\nAll BPE-GPT integration tests passed!")


if __name__ == "__main__":
    main()

