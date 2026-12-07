"""Deterministic, RNG-free, batched validation (additive; Phase 17).

Scores every next-token target exactly once with overlapping windows
(stride = block_size // 2), identical in method to
``evaluate_full_dataset.evaluate_full_dataset`` but batched and device-aware.
No random numbers are drawn, so training RNG state cannot be disturbed.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _window_plan(n_targets, block_size):
    stride = block_size // 2
    plan = []
    prev_end = 0
    start = 0
    while start < n_targets:
        end = min(start + block_size, n_targets)
        plan.append((start, end, max(0, prev_end - start)))
        prev_end = end
        if end == n_targets:
            break
        start += stride
    return plan


def evaluate_sliding_window(model, data, block_size, device, batch_size=256,
                            collect_token_nll=False, collect_correct=False):
    if data.ndim != 1 or data.dtype != torch.long:
        raise ValueError("data must be a 1D long tensor")
    if len(data) < 2 or block_size <= 1:
        raise ValueError("need at least 2 tokens and block_size > 1")
    n = len(data) - 1
    plan = _window_plan(n, block_size)
    full = [p for p in plan if p[1] - p[0] == block_size]
    short = [p for p in plan if p[1] - p[0] != block_size]

    was_training = model.training
    data_dev = data.to(device)
    total = 0.0
    count = 0
    nll_all = torch.zeros(n, dtype=torch.float32) if collect_token_nll else None
    correct_all = torch.zeros(n, dtype=torch.bool) if collect_correct else None
    offs = torch.arange(block_size, device=device).unsqueeze(0)
    try:
        model.eval()
        with torch.inference_mode():
            for i in range(0, len(full), batch_size):
                chunk = full[i:i + batch_size]
                starts = torch.tensor([c[0] for c in chunk], device=device)
                ss = torch.tensor([c[2] for c in chunk], device=device)
                idx = starts.unsqueeze(1) + offs
                x, y = data_dev[idx], data_dev[idx + 1]
                logits = model(x)
                nll = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]).float(),
                    y.reshape(-1), reduction="none",
                ).reshape(len(chunk), block_size)
                mask = offs >= ss.unsqueeze(1)
                total += float((nll.double() * mask).sum().item())
                count += int(mask.sum().item())
                preds = logits.argmax(dim=-1) if collect_correct else None
                if collect_token_nll:
                    for b, (s, _, sc) in enumerate(chunk):
                        nll_all[s + sc:s + block_size] = nll[b, sc:].float().cpu()
                if collect_correct:
                    for b, (s, _, sc) in enumerate(chunk):
                        correct_all[s + sc:s + block_size] = (
                            preds[b, sc:] == y[b, sc:]
                        ).cpu()
            for s, e, sc in short:
                x = data_dev[s:e].unsqueeze(0)
                y = data_dev[s + 1:e + 1]
                short_logits = model(x)[0]
                nll = F.cross_entropy(short_logits.float(), y, reduction="none")
                total += float(nll[sc:].double().sum().item())
                count += int(nll[sc:].numel())
                if collect_token_nll:
                    nll_all[s + sc:e] = nll[sc:].float().cpu()
                if collect_correct:
                    correct_all[s + sc:e] = (
                        short_logits[sc:].argmax(dim=-1) == y[sc:]
                    ).cpu()
    finally:
        model.train(was_training)
    if count != n:
        raise RuntimeError(f"scored {count} targets, expected {n}")
    ce = total / count
    out = {"cross_entropy": ce, "perplexity": math.exp(ce),
           "evaluated_targets": count}
    if collect_token_nll:
        out["token_nll"] = nll_all
    if collect_correct:
        out["token_correct"] = correct_all
    return out


def fixed_monitor_subset(data, block_size, n_windows):
    """Deterministic, evenly spaced, non-overlapping windows (no RNG)."""
    n_possible = (len(data) - 1) // block_size
    n_windows = min(n_windows, n_possible)
    step = max(1, n_possible // n_windows)
    starts = [i * step * block_size for i in range(n_windows)]
    return starts


def evaluate_fixed_subset(model, data, block_size, device, n_windows=64):
    starts = fixed_monitor_subset(data, block_size, n_windows)
    was_training = model.training
    data_dev = data.to(device)
    total = 0.0
    offs = torch.arange(block_size, device=device).unsqueeze(0)
    try:
        model.eval()
        with torch.inference_mode():
            idx = torch.tensor(starts, device=device).unsqueeze(1) + offs
            logits = model(data_dev[idx])
            total = float(F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(),
                data_dev[idx + 1].reshape(-1), reduction="sum").item())
    finally:
        model.train(was_training)
    n = len(starts) * block_size
    return {"cross_entropy": total / n, "evaluated_targets": n,
            "label": "monitoring-only (fixed subset, not for checkpoint selection)"}
