"""Gradient measurement helpers for Phase 17 (additive; trainer.py is unchanged).

``clip_and_measure`` must be called ONCE per optimizer update, after all
micro-batch gradients have been accumulated and before ``optimizer.step()``.
"""

from __future__ import annotations

import math

import torch


def total_grad_norm(parameters):
    grads = [p.grad.detach() for p in parameters if p.grad is not None]
    if not grads:
        return 0.0
    norms = torch.stack([torch.linalg.vector_norm(g.float(), 2) for g in grads])
    return float(torch.linalg.vector_norm(norms, 2).item())


def clip_and_measure(model, max_norm):
    """Clip accumulated gradients and return pre/post-clip statistics."""
    if max_norm <= 0:
        raise ValueError("max_norm must be positive")
    params = [p for p in model.parameters() if p.grad is not None]
    pre = total_grad_norm(params)
    finite = math.isfinite(pre)
    if finite:
        torch.nn.utils.clip_grad_norm_(params, max_norm)
    post = total_grad_norm(params)
    return {
        "pre_clip_norm": pre,
        "post_clip_norm": post,
        "clipped": bool(finite and pre > max_norm),
        "finite": finite,
    }


class GradientStats:
    """Accumulates per-update statistics over optimizer updates."""

    def __init__(self, max_norm, accumulation_steps=1, micro_batch_size=1,
                 block_size=64):
        self.max_norm = max_norm
        self.accumulation_steps = accumulation_steps
        self.micro_batch_size = micro_batch_size
        self.block_size = block_size
        self.records = []

    @property
    def effective_batch_size(self):
        return self.micro_batch_size * self.accumulation_steps

    @property
    def tokens_per_update(self):
        return self.effective_batch_size * self.block_size

    def record(self, stats):
        self.records.append(stats)

    def summary(self):
        n = len(self.records)
        if n == 0:
            return {"updates": 0}
        pre = [r["pre_clip_norm"] for r in self.records if r["finite"]]
        post = [r["post_clip_norm"] for r in self.records if r["finite"]]
        return {
            "updates": n,
            "effective_batch_size": self.effective_batch_size,
            "tokens_per_update": self.tokens_per_update,
            "accumulation_steps": self.accumulation_steps,
            "non_finite_updates": sum(1 for r in self.records if not r["finite"]),
            "pct_clipped": 100.0 * sum(1 for r in self.records if r["clipped"]) / n,
            "pre_clip_mean": sum(pre) / len(pre) if pre else float("nan"),
            "pre_clip_max": max(pre) if pre else float("nan"),
            "post_clip_mean": sum(post) / len(post) if post else float("nan"),
            "post_clip_max": max(post) if post else float("nan"),
        }
