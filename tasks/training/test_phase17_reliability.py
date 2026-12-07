from __future__ import annotations

import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tasks.data.prepare_bpe_data import prepare_bpe_data
from tasks.model.generate_text import CHECKPOINT_PATH, load_model_and_tokenizer
from tasks.model.generation import generate
from tasks.model.gpt_model import GPTModel
from tasks.tokenizer.bpe_tokenizer import BPETokenizer
from tasks.tokenizer.character_tokenizer import CharacterTokenizer
from tasks.training import evaluate_full_dataset as eval_full_mod
from tasks.training.checkpoint import (
    extract_model_config,
    resolve_tokenizer_path,
    verify_checkpoint_strict_load,
)
from tasks.training.evaluate_full_dataset import evaluate_full_dataset
from tasks.training.reliable_eval import (
    evaluate_fixed_subset,
    evaluate_sliding_window,
)
from tasks.training.trainer import estimate_loss

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CANDIDATE_CHECKPOINT = (
    PROJECT_ROOT
    / "experiments"
    / "phase13"
    / "candidate_runs"
    / "continuation-1500-constant-seed42"
    / "latest_checkpoint.pt"
)


def _tiny_arch():
    return {
        "vocab_size": 32,
        "block_size": 8,
        "embedding_dim": 8,
        "num_heads": 2,
        "num_layers": 1,
        "expansion_factor": 2,
        "dropout": 0.0,
        "tie_weights": True,
    }


def _tiny_model(arch=None):
    cfg = arch or _tiny_arch()
    return GPTModel(
        vocab_size=cfg["vocab_size"],
        max_seq_len=cfg["block_size"],
        embedding_dim=cfg["embedding_dim"],
        num_heads=cfg["num_heads"],
        num_layers=cfg["num_layers"],
        expansion_factor=cfg["expansion_factor"],
        dropout=cfg["dropout"],
        tie_weights=cfg["tie_weights"],
    )


def test_extract_model_config_supports_flat_and_nested_schemas():
    arch = _tiny_arch()
    flat_ckpt = {"config": {**arch, "tokenizer_path": "data/tokenized/bpe_tokenizer.json"}}
    nested_ckpt = {
        "config": {
            "batch_size": 2,
            "experiment": {"architecture": dict(arch)},
        }
    }

    extracted_flat = extract_model_config(flat_ckpt)
    extracted_nested = extract_model_config(nested_ckpt)

    for key, val in arch.items():
        assert extracted_flat[key] == val
        assert extracted_nested[key] == val
    assert extracted_flat["tokenizer_path"] == "data/tokenized/bpe_tokenizer.json"


def test_extract_model_config_rejects_missing_required_keys():
    incomplete = {"config": {"vocab_size": 32, "block_size": 8}}
    with pytest.raises(ValueError, match="missing required keys"):
        extract_model_config(incomplete)

    with pytest.raises(ValueError, match="dictionary 'config'"):
        extract_model_config({"step": 1})


def test_load_model_and_tokenizer_supports_v1_and_nested_candidate():
    m_v1, tok_v1, _, cfg_v1 = load_model_and_tokenizer(CHECKPOINT_PATH)
    m_cand, tok_cand, _, cfg_cand = load_model_and_tokenizer(CANDIDATE_CHECKPOINT)

    assert cfg_v1["vocab_size"] == tok_v1.vocab_size == 569
    assert cfg_cand["vocab_size"] == tok_cand.vocab_size == 569
    assert cfg_cand["block_size"] == 64
    assert m_v1.training is False
    assert m_cand.training is False


def test_evaluate_full_dataset_cli_supports_nested_checkpoint(
    tmp_path,
    monkeypatch,
):
    arch = _tiny_arch()
    tok = BPETokenizer(num_merges=0)
    tok.train("abcdefghijklmnopqrstuvwxyz0123456789 \n")
    arch["vocab_size"] = tok.vocab_size
    model = _tiny_model(arch)

    tok_path = tmp_path / "bpe.json"
    tok.save(tok_path)
    tr_path = tmp_path / "train.txt"
    va_path = tmp_path / "val.txt"
    tr_path.write_text("abcd efgh " * 20, encoding="utf-8")
    va_path.write_text("ijkl mnop " * 10, encoding="utf-8")

    ckpt_path = tmp_path / "nested.pt"
    torch.save(
        {
            "step": 7,
            "model_state_dict": model.state_dict(),
            "config": {
                "tokenizer_path": str(tok_path),
                "experiment": {"architecture": arch},
            },
        },
        ckpt_path,
    )

    monkeypatch.setattr(eval_full_mod, "TRAIN_PATH", tr_path)
    monkeypatch.setattr(eval_full_mod, "VAL_PATH", va_path)
    monkeypatch.setattr(sys, "argv", ["eval", "--checkpoint", str(ckpt_path)])
    eval_full_mod.main()


def test_resolve_tokenizer_path_portability_and_error(tmp_path):
    tok_rel = Path("data") / "tokenized" / "bpe_tokenizer.json"
    tok_dest = tmp_path / tok_rel
    tok_dest.parent.mkdir(parents=True)
    shutil.copy2(PROJECT_ROOT / tok_rel, tok_dest)

    # Relocated legacy Windows absolute path falls back to project-relative path.
    relocated = resolve_tokenizer_path(
        {"config": {"tokenizer_path": r"Z:\moved_machine\project\data\tokenized\bpe_tokenizer.json"}},
        project_root=tmp_path,
    )
    assert relocated == tok_dest

    # Relative path resolves directly.
    assert (
        resolve_tokenizer_path(
            {"config": {"tokenizer_path": str(tok_rel)}},
            project_root=tmp_path,
        )
        == tok_dest.resolve()
    )

    # Omitted tokenizer_path resolves to default under root.
    assert (
        resolve_tokenizer_path({"config": {}}, project_root=tmp_path) == tok_dest
    )

    # Missing file fails clearly.
    with pytest.raises(FileNotFoundError, match="Tokenizer file not found"):
        resolve_tokenizer_path(
            {"config": {"tokenizer_path": "missing/tok.json"}},
            project_root=tmp_path,
        )


def test_character_tokenizer_rejects_boolean_and_out_of_range_ids():
    tok = CharacterTokenizer().train("hello world")
    with pytest.raises(TypeError, match="integer"):
        tok.decode([True])
    with pytest.raises(TypeError, match="integer"):
        tok.decode([False])
    with pytest.raises(ValueError, match="Unknown token ID"):
        tok.decode([tok.vocab_size + 5])


def test_verify_checkpoint_strict_load_accepts_valid_and_rejects_mismatch(
    tmp_path,
):
    arch = _tiny_arch()
    model = _tiny_model(arch)

    good_path = tmp_path / "good.pt"
    torch.save(
        {
            "step": 1,
            "model_state_dict": model.state_dict(),
            "config": {"experiment": {"architecture": arch}},
        },
        good_path,
    )
    loaded_model, ckpt, cfg = verify_checkpoint_strict_load(good_path)
    assert ckpt["step"] == 1
    assert cfg["vocab_size"] == arch["vocab_size"]
    assert sum(p.numel() for p in loaded_model.parameters()) > 0

    # Missing key must fail strictly.
    missing_state = dict(model.state_dict())
    first_key = next(iter(missing_state))
    missing_state.pop(first_key)
    bad_missing_path = tmp_path / "missing_key.pt"
    torch.save(
        {
            "step": 1,
            "model_state_dict": missing_state,
            "config": arch,
        },
        bad_missing_path,
    )
    with pytest.raises(RuntimeError, match="Missing key"):
        verify_checkpoint_strict_load(bad_missing_path)

    # Unexpected key must fail strictly.
    extra_state = dict(model.state_dict())
    extra_state["unexpected.weight"] = torch.zeros(1)
    bad_extra_path = tmp_path / "extra_key.pt"
    torch.save(
        {
            "step": 1,
            "model_state_dict": extra_state,
            "config": arch,
        },
        bad_extra_path,
    )
    with pytest.raises(RuntimeError, match="Unexpected key"):
        verify_checkpoint_strict_load(bad_extra_path)

    # Shape mismatch must fail strictly.
    bad_shape_state = dict(model.state_dict())
    bad_shape_state[first_key] = torch.zeros(1, 1)
    bad_shape_path = tmp_path / "shape_mismatch.pt"
    torch.save(
        {
            "step": 1,
            "model_state_dict": bad_shape_state,
            "config": arch,
        },
        bad_shape_path,
    )
    with pytest.raises(RuntimeError, match="size mismatch"):
        verify_checkpoint_strict_load(bad_shape_path)


def test_rng_isolation_across_eval_data_prep_and_greedy_generation(tmp_path):
    arch = _tiny_arch()
    model = _tiny_model(arch)

    tok = BPETokenizer(num_merges=5)
    tok.train("abcdefg hijklmn opqrstu vwxyz\n")
    tok_path = tmp_path / "tok.json"
    tok.save(tok_path)

    tr_file = tmp_path / "tr.txt"
    va_file = tmp_path / "va.txt"
    tr_file.write_text("abcdefg hijklmn opqrstu vwxyz\n" * 20, encoding="utf-8")
    va_file.write_text("abcdefg hijklmn opqrstu vwxyz\n" * 10, encoding="utf-8")

    random.seed(777)
    np.random.seed(777)
    torch.manual_seed(777)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(777)

    py_before = random.getstate()
    np_before = np.random.get_state()[1].copy()
    th_before = torch.get_rng_state()
    cuda_before = (
        [s.clone() for s in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else []
    )

    tr_data, va_data, _ = prepare_bpe_data(
        train_path=tr_file,
        val_path=va_file,
        tokenizer_path=tok_path,
    )
    _ = estimate_loss(
        model,
        tr_data,
        va_data,
        batch_size=2,
        block_size=arch["block_size"],
        eval_iters=3,
        device="cpu",
    )
    eval_data = torch.tensor([i % arch["vocab_size"] for i in range(40)], dtype=torch.long)
    _ = evaluate_full_dataset(model, eval_data, arch["block_size"], torch.device("cpu"))
    _ = evaluate_sliding_window(model, eval_data, arch["block_size"], torch.device("cpu"))
    _ = evaluate_fixed_subset(model, eval_data, arch["block_size"], torch.device("cpu"), n_windows=2)
    _ = generate(
        model,
        torch.tensor([[1, 2, 3]], dtype=torch.long),
        max_new_tokens=4,
        block_size=arch["block_size"],
        strategy="greedy",
    )

    assert random.getstate() == py_before
    assert np.array_equal(np.random.get_state()[1], np_before)
    assert torch.equal(torch.get_rng_state(), th_before)
    if torch.cuda.is_available():
        for expected_cuda, actual_cuda in zip(
            cuda_before,
            torch.cuda.get_rng_state_all(),
        ):
            assert torch.equal(expected_cuda, actual_cuda)
