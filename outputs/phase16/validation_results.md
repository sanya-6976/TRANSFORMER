# Phase 16 — Automated Validation Results

**Environment:** `.venv` — Python `3.15.2`, PyTorch `2.15.0+cpu`, `pytest 9.2.0`, `ruff 0.17.6`  
**Policy:** Per Phase 16 rules, **zero source files or historical artifacts were modified** to make checks pass. Every failure and warning is reported verbatim.

---

## 1. Summary Table

| Check | Command | Exit Code | Result |
|---|---|---:|---|
| Unit & integration test suite | `.\.venv\Scripts\python.exe -m pytest -v --tb=short` | `1` | **157 passed, 3 failed** (`160` collected across `28` test files; `0` warnings; `31.48 s`) |
| Static lint (`ruff`) | `.\.venv\Scripts\python.exe -m ruff check .` | `1` | **5 pre-existing `ISC004` errors** (all in `tasks/evaluation/ingest_phase15_human_evaluation.py`) |
| Python bytecode compilation | `.\.venv\Scripts\python.exe -m compileall -q -x "(\.venv\|\.venv-gpu\|\.git\|__pycache__)" .` | `0` | **Passed** (0 syntax/compilation errors) |
| Git diff stability | `git diff --stat` vs. pre-Phase-16 snapshot | `0` | **Identical** (`79 files changed, 1948 insertions(+), 1105 deletions(-)`, SHA-256 `9c6275b2...854e827` — all pre-existing) |
| Git status delta | `git status --porcelain` vs. pre-Phase-16 snapshot | `0` | **Only `?? outputs/phase16/` added** (`120 → 121` entries; `0` removed) |
| Protected artifacts integrity | SHA-256 of 30 files (24 `.pt` checkpoints + 6 data/tokenizer files) | `0` | **30 / 30 bit-identical** (`0` missing, `0` mismatches) |
| Historical outputs integrity | SHA-256 of 36 files (incl. `outputs/**/*.json`) | `0` | **36 / 36 bit-identical** (`0` mismatches) |

---

## 2. Pytest Results (`157 passed, 3 failed, 0 warnings`)

All **157** core model, tokenizer, data loader, training, checkpoint, reproducibility, SDPA, next-token trace, generation, advanced decoding, safety guard, and Phase 15 automated tests **PASSED**.

### 2.1 Recorded Failures (3 — All Pre-Existing)
All three failures occur in `tasks/evaluation/test_phase15_human_evaluation.py` (created `2026-12-07 18:05:41`, predating Phase 16):

1. `tasks/evaluation/test_phase15_human_evaluation.py::test_human_evaluation_artifacts_exist_and_parse`  
   - `FileNotFoundError: [Errno 2] No such file or directory: 'C:\Users\Sanya\OneDrive\Documents\PROJECTS\TRANSFORMER\outputs\phase15\human_evaluation_results.json'` (line 13)
2. `tasks/evaluation/test_phase15_human_evaluation.py::test_human_evaluation_aggregates`  
   - Same `FileNotFoundError` for `outputs/phase15/human_evaluation_results.json` (line 25)
3. `tasks/evaluation/test_phase15_human_evaluation.py::test_human_comparison_ids_are_complete`  
   - Same `FileNotFoundError` for `outputs/phase15/human_evaluation_results.json` (line 47)

**Cause:** The Phase 15 human-evaluation output artifact (`outputs/phase15/human_evaluation_results.json`) has not been generated/committed in `outputs/phase15/` (consistent with `outputs/phase15/phase15_summary.md` reporting human review awaiting participation). Phase 16 did not modify `outputs/phase15/` or the test file.

### 2.2 Test Collection Note (29 Script-Style `test_*.py` Files)
Of **57** `test_*.py` modules under `tasks/`:
- **28** modules contain `pytest`-discoverable `def test_*` tests (`160` collected cases).
- **29** earlier educational/module files collect **`0` pytest items** (script-style `if __name__ == "__main__":` or module helpers), including:
  - `tasks/data/test_prepare_dataset.py`
  - `tasks/model/test_attention_residual_block.py`, `test_attention_score.py`, `test_attention_softmax.py`, `test_bpe_gpt_integration.py`, `test_casual_mask.py`, `test_complete_transformer_integration.py`, `test_embedding.py`, `test_feed_forward.py`, `test_feed_forward_complete.py`, `test_feed_forward_residual.py`, `test_gelu.py`, `test_gpt_model.py`, `test_input_embedding.py`, `test_language_model_head.py`, `test_language_model_softmax.py`, `test_layer_norm.py`, `test_multi_head_causal_attention.py`, `test_next_token_prediction.py`, `test_positional_embedding.py`, `test_pre_norm_residual.py`, `test_qkv_projection.py`, `test_residual_connection.py`, `test_scaled_dot_product_attention.py`, `test_transformer_block.py`, `test_transformer_stack.py`, `test_transformer_stack_casual.py`, `test_weight_tying.py`, `test_weighted_sum.py`.
- These script-style files were intentionally not executed outside `pytest` without verifying each is write-free (`test_prepare_dataset.py`, for instance, targets dataset splitting); Phase 16's own read-only runtime scripts directly verified `GPTModel`, weight tying, causal masking, SDPA, embeddings, and BPE round-trip in memory.
- Note also: `README.md` (line 297) still quotes an older `121 tests passed` count from pre-Phase-13.4; the suite has since grown to `160` collected items.

---

## 3. Ruff Lint Findings (5 — All Pre-Existing)

`ruff check .` (and `ruff check tasks attention_score Gradient_Backproportion SOFTMAX`) reported **5 errors**, all rule `ISC004` (*Unparenthesized implicit string concatenation in collection*, unsafe fix available) in the single untracked file `tasks/evaluation/ingest_phase15_human_evaluation.py` (authored `2026-12-07 18:05:30`, before Phase 16):

| # | File | Line | Rule | Message |
|---:|---|---:|---|---|
| 1 | `tasks/evaluation/ingest_phase15_human_evaluation.py` | 218 | `ISC004` | Unparenthesized implicit string concatenation in collection |
| 2 | `tasks/evaluation/ingest_phase15_human_evaluation.py` | 221 | `ISC004` | Unparenthesized implicit string concatenation in collection |
| 3 | `tasks/evaluation/ingest_phase15_human_evaluation.py` | 303 | `ISC004` | Unparenthesized implicit string concatenation in collection |
| 4 | `tasks/evaluation/ingest_phase15_human_evaluation.py` | 387 | `ISC004` | Unparenthesized implicit string concatenation in collection |
| 5 | `tasks/evaluation/ingest_phase15_human_evaluation.py` | 391 | `ISC004` | Unparenthesized implicit string concatenation in collection |

All other Python files in the repository had **0 Ruff findings**.

---

## 4. Python Compilation Check

Command:
```powershell
.\.venv\Scripts\python.exe -m compileall -q -x "(\.venv|\.venv-gpu|\.git|__pycache__)" .
```
- **Exit code:** `0` (clean; no syntax errors or warnings).

---

## 5. Git Status, Git Diff, and Protected-File Verification

- **Git warning (pre-existing):** `warning: in the working copy of '.gitignore', LF will be replaced by CRLF the next time Git touches it`.
- **`git diff --stat` before vs. after Phase 16:** **100% identical** (`79 files changed, 1948 insertions(+), 1105 deletions(-)`, full `git diff` SHA-256 `9c6275b216fcf9f97729845024817fe4b6e686d8f14636ae3000cb38b854e827`). Zero tracked files were touched during Phase 16.
- **`git status --porcelain` delta:**
  - Before Phase 16: `120` entries (pre-existing dirty working tree from Phases 12–15 + untracked root file `cation`).
  - After Phase 16: `121` entries.
  - Added: **`['?? outputs/phase16/']`** only.
  - Removed: **`[]`**.
- **Protected key artifacts SHA-256 verification (`30 / 30` matched, plus `36 / 36` historical output/data files matched):**
  - Original v1.0 (`checkpoints/shakespeare_continuation/best_checkpoint.pt`): `ff8c75dfeac30b7d5a8fb108ecdef81fe71c086c072d995024389c23e7d390f7` — **UNCHANGED**
  - Phase 14/15 Candidate (`experiments/phase13/candidate_runs/continuation-1500-constant-seed42/latest_checkpoint.pt`): `16914a1946c13904898b1185d7722902e5ab36b30eee8bf46f816d004edd71f8` — **UNCHANGED**
  - Raw corpus (`data/raw/tinyshakespeare.txt`): `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed` — **UNCHANGED**
  - Train split (`data/processed/train.txt`): `4733e860c36f77983e1d3e4ae65a390d9a5c9d5bc006cd6dc0db58067f8b88ce` — **UNCHANGED**
  - Validation split (`data/processed/validation.txt`): `706890f58d0eba1e9b67cce09fb4a6189f2604adcf4f64bc27a0a56b8f1d40b6` — **UNCHANGED**
  - BPE tokenizer (`data/tokenized/bpe_tokenizer.json`): `189ea167a9a4b952c98c6a62f9f524a811c8fbd8fde24e23a0d22408ed071787` — **UNCHANGED**
  - All other 22 `.pt` checkpoints across `checkpoints/`, `backups/`, `experiments/phase13/`, `experiments/phase14/` — **UNCHANGED**.
- **Diagnostic scripts isolation:** All temporary Python scripts and JSON outputs used during Phase 16 were stored outside the repository in the conversation scratch directory, keeping the repository clean outside `outputs/phase16/`.
