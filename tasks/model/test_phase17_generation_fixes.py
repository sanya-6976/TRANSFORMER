from __future__ import annotations

import pytest
import torch
from torch import nn

from tasks.model.generate_text import (
    CHECKPOINT_PATH,
    decode_continuation,
    generate_from_prompt,
    load_model_and_tokenizer,
)
from tasks.model.generation import (
    _apply_repetition_and_frequency_penalties,
    generate,
    get_whitespace_token_ids,
)
from tasks.tokenizer.bpe_tokenizer import BPETokenizer


class CyclingTokensModel(nn.Module):
    """Test model emitting predictable token preferences across content & space."""

    def __init__(self, vocab_size, space_id, newline_id, preferred_ids):
        super().__init__()
        self.vocab_size = vocab_size
        self.space_id = space_id
        self.newline_id = newline_id
        self.preferred_ids = list(preferred_ids)
        self.calls = 0

    def forward(self, token_ids):
        logits = torch.zeros(
            token_ids.shape[0],
            token_ids.shape[1],
            self.vocab_size,
        )
        # Alternately prefer whitespace or content tokens so penalties only
        # suppress repeated content tokens when whitespace is exempted.
        last = int(token_ids[0, -1].item())
        if last in {self.space_id, self.newline_id}:
            for rank, tid in enumerate(self.preferred_ids):
                logits[..., tid] = 5.0 - 0.5 * rank
            logits[..., self.space_id] = 1.0
        else:
            logits[..., self.space_id] = 4.0
            for tid in self.preferred_ids:
                logits[..., tid] = 2.0
        self.calls += 1
        return logits


def test_whitespace_exempt_penalties_preserve_spaces_and_penalize_content():
    tok = BPETokenizer(num_merges=10).train("the the the\nand and\n")
    ws_ids = get_whitespace_token_ids(tok)
    space_id = tok.token_to_id[" "]
    newline_id = tok.token_to_id["\n"]
    the_id = tok.token_to_id.get("the", tok.encode("the")[0])
    assert space_id in ws_ids and newline_id in ws_ids

    # Build history saturated with spaces, newlines, and repeated word 'the'.
    history = [space_id] * 12 + [newline_id] * 4 + [the_id] * 4
    logits = torch.full((1, tok.vocab_size), 2.0)
    adjusted = _apply_repetition_and_frequency_penalties(
        logits,
        torch.tensor([history], dtype=torch.long),
        repetition_penalty=1.5,
        frequency_penalty=0.5,
        exempt_token_ids=ws_ids,
    )

    assert adjusted[0, space_id].item() == pytest.approx(2.0)
    assert adjusted[0, newline_id].item() == pytest.approx(2.0)
    # Content token 'the' (count=4): 2.0 / 1.5 - 0.5 * 4 = -0.6667
    assert adjusted[0, the_id].item() == pytest.approx(2.0 / 1.5 - 2.0)


@pytest.mark.parametrize(
    ("rep_penalty", "freq_penalty"),
    [(1.2, 0.0), (1.0, 0.5), (1.1, 0.25)],
)
def test_generate_with_tokenizer_exempts_whitespace_across_penalty_combos(
    rep_penalty,
    freq_penalty,
):
    tok = BPETokenizer(num_merges=10).train("alpha beta gamma alpha beta\n")
    space_id = tok.token_to_id[" "]
    newline_id = tok.token_to_id["\n"]
    word_ids = [tok.encode("alpha")[0], tok.encode("beta")[0], tok.encode("gamma")[0]]
    model = CyclingTokensModel(
        tok.vocab_size,
        space_id=space_id,
        newline_id=newline_id,
        preferred_ids=word_ids,
    )

    # Whitespace-rich prompt with repeated spaces and repeated words.
    prompt = "   alpha alpha  alpha \n   "
    prompt_ids = tok.encode(prompt)
    output = generate(
        model,
        torch.tensor([prompt_ids], dtype=torch.long),
        max_new_tokens=10,
        block_size=32,
        strategy="greedy",
        repetition_penalty=rep_penalty,
        frequency_penalty=freq_penalty,
        tokenizer=tok,
    )[0, len(prompt_ids):].tolist()

    # Spaces must continue to appear (never collapsed to 0) while preferred
    # repeated word 'alpha' switches after penalties take effect.
    assert output.count(space_id) >= 3
    assert word_ids[1] in output


def test_real_v1_checkpoint_whitespace_preserved_under_frequency_penalty():
    model, tok, device, cfg = load_model_and_tokenizer(CHECKPOINT_PATH)
    space_id = tok.token_to_id[" "]
    prompt = "And you, good sir! Pray, have you not a daughter"
    prompt_ids = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)

    torch.manual_seed(42)
    without_exempt = generate(
        model,
        prompt_ids,
        max_new_tokens=40,
        block_size=cfg["block_size"],
        strategy="combined",
        temperature=0.8,
        top_k=20,
        top_p=0.9,
        frequency_penalty=0.50,
    )[0, prompt_ids.shape[1]:].tolist()

    torch.manual_seed(42)
    with_exempt = generate(
        model,
        prompt_ids,
        max_new_tokens=40,
        block_size=cfg["block_size"],
        strategy="combined",
        temperature=0.8,
        top_k=20,
        top_p=0.9,
        frequency_penalty=0.50,
        tokenizer=tok,
    )[0, prompt_ids.shape[1]:].tolist()

    # Ordinary prompt sanity check as well
    ordinary_ids = torch.tensor([tok.encode("ROMEO:\n")], dtype=torch.long, device=device)
    torch.manual_seed(42)
    ordinary_out = generate(
        model,
        ordinary_ids,
        max_new_tokens=20,
        block_size=cfg["block_size"],
        strategy="combined",
        temperature=0.8,
        top_k=20,
        top_p=0.9,
        repetition_penalty=1.1,
        frequency_penalty=0.25,
        tokenizer=tok,
    )[0, ordinary_ids.shape[1]:].tolist()

    assert without_exempt.count(space_id) <= 4
    assert with_exempt.count(space_id) >= 12
    assert ordinary_out.count(space_id) >= 3


@pytest.mark.parametrize(
    ("prompt", "continuation"),
    [
        ("ROMEO:", "\nGood morrow"),
        ("ROMEO #1:", "\nGood morrow"),
        ("@#$%^", "abc"),
        ("ROMEO #1:", ""),
        ("Hath @ thy ^ word", " and $ more!"),
    ],
)
def test_decode_continuation_handles_unk_multiple_unks_and_empty(
    prompt,
    continuation,
):
    tok = BPETokenizer(num_merges=10).train(
        "ROMEO: Hath thy word Good morrow and more!\n"
    )
    prompt_ids = tok.encode(prompt)
    cont_ids = tok.encode(continuation) if continuation else []
    full_ids = prompt_ids + cont_ids

    decoded = decode_continuation(
        tok,
        full_ids,
        len(prompt_ids),
        skip_special_tokens=False,
    )
    expected = tok.decode(cont_ids, skip_special_tokens=False) if cont_ids else ""
    assert decoded == expected
    assert "ROMEO" not in decoded or "ROMEO" in continuation


def test_generate_from_prompt_return_continuation_excludes_unk_prompt():
    tok = BPETokenizer(num_merges=5).train("abc def\n")
    model = CyclingTokensModel(
        tok.vocab_size,
        space_id=tok.token_to_id[" "],
        newline_id=tok.token_to_id["\n"],
        preferred_ids=[tok.encode("a")[0]],
    )
    config = {"block_size": 32}
    complete, continuation = generate_from_prompt(
        model=model,
        tokenizer=tok,
        prompt="ab #1!",
        device=torch.device("cpu"),
        config=config,
        max_new_tokens=4,
        strategy="greedy",
        return_continuation=True,
    )

    assert "<UNK>" in complete
    assert "<UNK>" not in continuation
    assert len(continuation) > 0
