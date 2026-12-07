# Phase 16 — Deep Transformer Diagnostic Audit Summary

**Audit Date:** 2026-12-07  
**Project:** `C:\Users\Sanya\OneDrive\Documents\PROJECTS\TRANSFORMER`  
**Mode:** Strict read-only diagnostic audit (zero retraining, zero fine-tuning, zero source edits, zero v1.1 promotion, all protected files verified unchanged via SHA-256).

---

## Executive Answer: Why Is the Generated Text Poor?

**Your Transformer model is NOT broken.** Its architecture, causal mask, SDPA attention, weight tying, initialization, target shifting, cross-entropy loss, checkpoint weights, BPE round-trip encoding, and core decoding math are all verified **mathematically correct**.

The generated text is poor because **the model is massively undertrained using an ultra-noisy micro-batch (`batch_size = 2`, `128` tokens/step) on CPU**:

1. **Sub-epoch training:** `v1.0` (`step 1850`, `1,851` updates) has seen only **`236,928` tokens (`0.415` epochs — ~66% of training tokens never seen once!)**. The Phase 14 candidate (`step 3350`, `3,351` updates) has seen only **`428,928` tokens (`0.752` epochs — ~47% never seen once!)**.
2. **Trails a naive bigram table:** On this exact 569-token BPE vocabulary and 65,720-target validation split, a trivial **add-0.1 smoothed 1-token bigram count table** achieves **`3.2677` CE (`PPL 26.25`, `31.97%` top-1)** — beating **both** `v1.0` (`3.5723` CE, `PPL 35.60`, `31.80%` top-1) and the Phase 14 candidate (`3.3851` CE, `PPL 29.52`, `32.71%` top-1)!
3. **Whitespace masks true content failure:** Because `' '` (`25.3%`) and `'\n'` (`6.8%`) are standalone single-char tokens predicted at `97.2%` / `77.0%` top-1 accuracy, they account for **`93.8%` of all correct v1.0 predictions**. On the **`44,628` non-whitespace content tokens (`67.9%` of validation)**, v1.0 has **CE `5.002` (`PPL 148.7`) and `2.92%` top-1 accuracy** (candidate: **CE `4.763`, `PPL 117.1`, `4.10%` top-1**)!
4. **Attention heads & positional embeddings barely emerged:** In v1.0, `block_0.ffn` L2 (`6.995`) is **37×** `block_0.attention` L2 (`0.189`), Layer 0 attention entropies are `0.84–0.995` (near-uniform), positional embedding adjacent cosine similarity is only `0.087` (jumping ~3× to `0.257` by step 3,350 alongside a `21.8%` relative L2 weight shift), and **`k = 32` context outperforms `k = 64`** (`3.513` vs `3.556` v1.0; `3.338` vs `3.363` candidate) because near-uniform attention dilutes on older tokens.
5. **Extreme gradient noise at `batch_size = 2`:** Independent `B = 2` mini-batch gradients have a pairwise cosine similarity of only **`0.026–0.028`** (`>97%` orthogonal noise, vs **`0.618`** at `B = 64` — **23× higher**!), causing **`100.0%` of batches to be clipped at `max_grad_norm = 1.0`** (`0.0%` clipped at `B = 32/64`).
6. **Hardware left on the table:** All training ran on CPU (`.venv`, PyTorch `2.15.0+cpu`), while the laptop's **NVIDIA GeForce RTX 4050 (6 GiB)** in `.venv-gpu` (`2.14.1+cu130`) evaluates all 65,720 validation targets in **`0.51 s`** at `B = 64` (**`24×` faster** than 10-thread CPU at `B = 64`, **`109×` faster** than `bs = 1`).

---

## 1. What Works Correctly

- **GPT architecture (`tasks/model/gpt_model.py` & submodules):** Exact `1,271,481` unique trainable parameters; clean Pre-LayerNorm residual stack (`6L × 4H × 128d`, `4×` GELU FFN); proper GPT-2 residual init (`(2L)^-0.5 = 0.005774`); `0` NaNs/Infs across all 77 parameter tensors and 37.4M evaluated validation logits.
- **Causal masking & zero future-token leakage:** Upper-triangle attention weights max = `0.0`; future-token perturbation diff on past logits = `0.0`; exact Jacobian `∂logits[19]/∂emb[20..63] = 0.0` for **both** manual and SDPA paths.
- **SDPA parity (Phase 13.6):** Matches manual attention within `3.81e-6` (v1.0) / `4.29e-6` (candidate) max abs diff on `16×64` validation batch, with **`100.0%` top-1 agreement** across sequence lengths `T = 1..64`.
- **Weight tying:** Exact `0.0` diff between token embedding and LM head weights in checkpoints; shared `Parameter` object / `data_ptr()` preserved after `strict=True` `load_state_dict` across all **24/24** `.pt` files.
- **Loss & target shifting:** `get_batch` produces properly shifted `(x, y)` pairs (`y[t] == x[t+1]`); `LanguageModelLoss` flattens safely with `.reshape` and checks finiteness.
- **Dataset split integrity:** Pure ASCII (`0` `<UNK>` in train/val), `0` exact 32/48/64/128-char cross-split window overlaps, clean universal-newline reconstruction (`raw == train + val`), no tokenizer leakage (`train.txt` only).
- **BPE tokenizer correctness:** `100%` exact round-trip on full `train.txt` (`570,467` tokens) and `validation.txt` (`65,721` tokens); valid merge ordering (`0` duplicate merges/products); byte-identical save/load; deterministic encoding.
- **Checkpoint weights & core decoding math:** All 24 checkpoints load strictly (`0` missing/unexpected keys); `0.0` logit diff across independent loaders; benign `628–630`-byte size diff on same-step `best`/`latest` is purely PyTorch ZIP prefix naming; `greedy`, `temperature`, `top_k` (including ties), `top_p`, and `combined` math are exact and fixed-seed reproducible.
- **Probability calibration:** Well-calibrated uncertainty (`ECE = 0.022` v1.0, `0.030` candidate) — no runaway overconfidence.
- **No overfitting:** Full `val − train` gap is only `+0.059` (v1.0, `1.017×`) and `+0.089` (candidate, `1.027×`), explained largely by chronological play shift (*The Tempest* `+0.098–0.116` nats above *The Taming of the Shrew*).

---

## 2. Confirmed Problems

### Critical / High-Severity Methodological Weaknesses (Class B)
1. **Severe undertraining (`RC-01`):** `0.415` epochs (v1.0) / `0.752` epochs (candidate); losses still dropping steeply (`-0.10` to `-0.15` nats/1k upd).
2. **Tiny `batch_size = 2` (`RC-02`):** `128` tokens/step, pairwise grad cosine SNR `0.026–0.028`, `100.0%` gradient clipping at `max_grad_norm = 1.0`.
3. **CPU-only training (`RC-03`):** `.venv` has CPU-only PyTorch; Phase 13/14 scripts explicitly forbid CUDA despite working RTX 4050 in `.venv-gpu` (`24×` batched speedup).
4. **Short context × unmerged whitespace (`RC-04`):** `33.1%` train / `32.1%` val tokens are standalone `' '` or `'\n'`, shrinking `block_size = 64` to **~20 words (~4 lines)**.
5. **Noisy `1,280`-token checkpoint selection (`RC-05`):** `σ = 0.054–0.055` (`29.8%` mis-rank rate between step 3000 and 3350); **`best_checkpoint.pt` was WORSE than `latest_checkpoint.pt` in 4 of 5 divergent runs**.
6. **Chronological play shift & missing independent test set (`RC-07`):** `40.0%` of validation speaker turns are unseen (*The Tempest*); `6.47%` word OOV; no independent test split exists.
7. **LR scheduling quirk (`RC-08`):** Constant `3e-4` in v1.0; Phase 13/14 cosine restarts warmup from `4e-6` mid-continuation despite warm AdamW moments and decays prematurely while undertrained.
8. **Untrained `<EOS>` / special tokens (`RC-15`):** IDs `0..3` appear `0` times in corpus; `encode("<EOS>")` breaks into `<UNK>` chars.

### Confirmed Implementation / Performance Bugs (Class A)
- **`RC-06` (Medium–High when enabled):** `_apply_repetition_and_frequency_penalties` (`tasks/model/generation.py`) penalizes standalone `' '` and `'\n'` across the entire unbounded prompt+generation history, causing **whitespace starvation** (`freq=0.50` collapses `space_frac` `0.41 → 0.12`, hitting `0.05` on `dialogue_val` and turning half of words into fused non-words like `andtraburth` / `wagrllownonterdurtheringisar`).
- **`RC-12` (Medium):** Nested Phase 13/14 checkpoint schema crashes `generate_text.load_model_and_tokenizer` (and `evaluate_generation_quality.py`, `trace_next_token.py`) and `evaluate_full_dataset.main` with **`KeyError: 'vocab_size'`**.
- **`RC-13` (Medium):** Unmemoized `BPETokenizer.encode()` is **~170× slower** than equivalent word-memoized min-rank encoding (`~150 s` vs `0.88 s` on `train.txt`); `run_phase15.py` double-encodes both splits.
- **`RC-16`–`RC-21` (Low):** Windows CRLF injection (`+40,000` `\r` bytes in `data/processed/*`); `generate_text.py:301` `<UNK>` string-slicing misalignment; `BaseTokenizer.validate_token_ids` accepts `bool`; v1.0 embeds hardcoded absolute Windows `tokenizer_path`; `prepare_bpe_data()` advances global RNG during sanity check; `evaluate_phase14.py` `"strict_load_artifact"` omits `load_state_dict(..., strict=True)`.
- **Pre-existing validation failures:** `3` failing tests in `tasks/evaluation/test_phase15_human_evaluation.py` (missing `outputs/phase15/human_evaluation_results.json`) and `5` `ISC004` Ruff errors in `tasks/evaluation/ingest_phase15_human_evaluation.py`.

---

## 3. What Remains Uncertain / Requires Further Evidence

- **Exact validation CE ceiling of `1.27M` (`6L × 128d`, `T = 64`, 569-vocab) once trained to convergence:** Needs an actual multi-epoch GPU run (`IMP-03`) to measure where overfitting starts and what text fluency `1.27M` achieves on Tiny Shakespeare.
- **Optimal dropout (`0.1` vs `0.2`) and weight decay (`0.01` vs `0.1` on 2D weights only):** Cannot be observed until multi-epoch training enters the overfitting regime.
- **Relative gain of context expansion (`64 → 256`) vs. improved BPE (`Ġ` leading space, `1k–2k` vocab) vs. model scaling (`3M–10M`) vs. Complete Works (`5.4 MB`):** Must be measured via tokenizer-invariant **bits-per-character (`bpc`)** after the baseline training fix.
- **Human-evaluated semantic quality:** Phase 15 blind human ratings have not yet been collected.

---

## 4. Most Important Root Causes (Top 5 Ranked by Impact)

1. **`RC-01` — Severe undertraining** (`0.415` / `0.752` epochs total; non-whitespace PPL `148.7` / `117.1`).
2. **`RC-02` — Tiny `batch_size = 2` (`128` tok/step)** (grad cosine SNR `0.026`, `100%` grad clipping).
3. **`RC-03` — CPU-only training** instead of the verified RTX 4050 GPU (`24×` batched speedup).
4. **`RC-04` — Short `64`-token context × unmerged whitespace (`33%` of tokens)** (`~20` words effective window).
5. **`RC-05` — Noisy `1,280`-token checkpoint selection** (`σ = 0.055`, mis-selected `best_checkpoint.pt` in 4/5 divergent runs).

---

## 5. Recommended Next Steps (Phase 17)

1. **Tooling quick wins (zero model change):** Memoize `BPETokenizer.encode()` (`IMP-01`), add batched GPU full-validation checkpoint selection (`IMP-02`), add `penalty_exempt_token_ids` + `penalty_window` (`IMP-06`), and unify flat/nested checkpoint loading + minor bugfixes (`IMP-07`).
2. **Primary experiment (same 1.27M arch, same 569-vocab, same splits — isolated dir):** Train **15–25 epochs (`~8.5M–14M` tokens)** on RTX 4050 (`.venv-gpu`) at **`batch_size = 64`**, `peak_lr ∈ {3e-4, 6e-4, 1e-3}` with linear warmup + cosine decay, decoupled AdamW weight decay on 2D weights only (`betas=(0.9, 0.95)`), and `dropout ∈ {0.0, 0.1, 0.2}` (`~2–3 min` per run!). Verify across 3 seeds (`42, 43, 44`).
3. **Evaluation upgrade:** Report `bpc`, non-whitespace CE/accuracy, bigram gap, add a deduplicated external public-domain Shakespeare play as a **genuine independent test set**, and run blind human evaluation (`IMP-08`).
4. **Iterative scaling (one factor at a time):** Expand context `64 → 256` (`IMP-09`), test leading-space BPE (`IMP-10`, compare in `bpc`), optionally expand to Complete Works (`IMP-11`) and `3M–10M` parameters (`IMP-12`).

---

## 6. What Should NOT Be Changed

- **Do NOT overwrite or promote** `checkpoints/shakespeare_continuation/best_checkpoint.pt` (v1.0) or any Phase 13/14 candidate checkpoint. Keep all existing data splits (`data/raw/`, `data/processed/`), `data/tokenized/bpe_tokenizer.json`, and historical `outputs/phase13*`–`outputs/phase15/` immutable as reference baselines.
- **Do NOT discard the core GPT architecture:** Pre-LN `TransformerBlock`, `MultiHeadCausalAttention` (manual + SDPA), `LanguageModelLoss`, `get_batch` target shift, GPT-2 residual init, and weight tying are all cleanly implemented and working.
- **Do NOT tune decoding penalties/temperatures expecting coherent prose** from the current undertrained checkpoints — fix training first.
- **Do NOT relabel `data/processed/validation.txt` as an independent test set.**

---

## 7. Is Further Diagnostic Investigation Required?

**No — the root causes of poor text quality are conclusively identified with overwhelming quantitative evidence.** You are ready to move directly to an approved, isolated **Phase 17** engineering + GPU training plan. The only remaining open measurement items (converged overfitting threshold, external test `bpc`, human ratings) naturally happen during Phase 17 execution.

---

## 8. Phase 16 Deliverables (`outputs/phase16/`)

1. `phase16_summary.md` — This executive summary
2. `16.1_baseline_inventory.md` — Hardware, `.venv` / `.venv-gpu`, 239-file inventory, 24 checkpoints
3. `16.2_dataset_audit.md` — Corpus stats, CRLF discrepancy, play/speaker shift, leakage checks
4. `16.3_tokenizer_audit.md` — BPE verification, whitespace/punct merges, dead IDs, n-gram baselines
5. `16.4_architecture_audit.md` — Param math, causality proof, SDPA parity, attention/weight health
6. `16.5_training_audit.md` — 16-checkpoint full train/val curves, 500-trial val noise, grad SNR/clipping
7. `16.6_prediction_audit.md` — Full 65,720-target accuracy, whitespace masking, calibration, context ablation
8. `16.7_checkpoint_inference_audit.md` — 24/24 strict load, schema crash, loader parity, ZIP diff explanation
9. `16.8_generation_audit.md` — Decoding math, 7-strategy metrics, verbatim samples, space-starvation proof
10. `16.9_root_cause_analysis.md` — Ranked Classes A–E root cause matrix
11. `16.10_improvement_roadmap.md` — Prioritized 18-item Tier 1/2/3 roadmap
12. `validation_results.md` — `pytest`, `ruff`, `compileall`, `git status`/`diff`, SHA-256 integrity

---

## 9. Final Acceptance Criteria Checklist

- [x] All ten subphases (`16.1`–`16.10`) completed with zero fabricated results.
- [x] Existing implementation inspected end-to-end.
- [x] Dataset and tokenizer audits completed (reusing Phase 15 audit where appropriate).
- [x] Architecture and training audits completed with runtime causality, SDPA, activation, noise, and gradient diagnostics.
- [x] Checkpoint and inference behaviour investigated across all 24 `.pt` files.
- [x] Generation behaviour analyzed across 5 base + 2 penalty strategies, 5 prompts, and 2 seeds.
- [x] Root causes ranked and classified (`A`–`E`) by evidence and severity.
- [x] Improvement roadmap documented across all 9 required areas without implementing changes.
- [x] Existing tests (`157 passed, 3 failed`) and static checks (`ruff`: 5 pre-existing errors; `compileall`: clean) executed and reported.
- [x] Protected files verified **100% unchanged** (`30/30` checkpoints/data/tokenizer + `36/36` outputs SHA-256 bit-identical; `git diff --stat` unchanged; only `outputs/phase16/` added).
- [x] No training or fine-tuning occurred.
- [x] No v1.1 promotion occurred.
