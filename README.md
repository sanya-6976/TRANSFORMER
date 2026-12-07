# Transformer From Scratch

A small, decoder-only GPT implemented in PyTorch for learning and
experimentation. The project walks through BPE tokenization, causal
self-attention, Transformer blocks, next-token training, checkpoint
continuation, evaluation, and autoregressive text generation.

This is an educational model, not a production language model. Its validation
loss improved during continuation, but generated text can be repetitive,
fragmented, or incoherent. The project does not claim Shakespeare-quality
generation.

## Project snapshot

| Item | Verified value |
|---|---|
| Python environment used for final checks | Python 3.15.2 |
| PyTorch used for final checks | 2.15.0+cpu |
| Device available in this environment | CPU; CUDA unavailable |
| Dataset | Included Tiny Shakespeare text |
| Tokenizer | BPE, 569-token vocabulary, 500 merges |
| Architecture | 6 layers, 4 heads, 128 embedding dimensions |
| Context length | 64 tokens |
| Expansion factor / dropout | 4 / 0.0 |
| Weight tying | Enabled |
| Trainable parameters | 1,271,481 |
| Selected checkpoint | `checkpoints/shakespeare_continuation/best_checkpoint.pt`, step 1850 |

## Architecture

The model predicts the next token from the tokens to its left. It embeds each
token and position, processes the sequence through six pre-LayerNorm decoder
blocks, and projects each final hidden state to vocabulary logits.

```text
Input Token IDs (B, T)
          |
          v
Token Embeddings + Learnable Positional Embeddings
          |
          v
Transformer Block x 6
  LayerNorm -> Causal Multi-Head Self-Attention -> Residual Add
  LayerNorm -> Feed-Forward (128 -> 512 -> 128, GELU) -> Residual Add
          |
          v
Final LayerNorm
          |
          v
Language Model Head (weight-tied to token embeddings)
          |
          v
Vocabulary Logits (B, T, 569)
```

For input representations \(X\), each attention head computes
\[
Q=XW_Q,\quad K=XW_K,\quad V=XW_V,\quad
\operatorname{Attention}(Q,K,V)=
\operatorname{softmax}\left(\frac{QK^\mathsf{T}}{\sqrt{d_k}}+M\right)V.
\]
The causal mask \(M\) is zero for current and earlier positions and
\(-\infty\) for future positions. Softmax therefore assigns future positions
zero probability, preventing a token from seeing later tokens during training.
Head outputs are concatenated and linearly projected.

Each block applies LayerNorm before attention and before the feed-forward
sublayer; each sublayer output is added back to its input. The feed-forward
network expands the width fourfold, applies GELU, and projects back to 128.
The output projection shares its weight matrix with the token embedding
(`weight tying`).

Training uses aligned windows `x = tokens[start:start+T]` and
`y = tokens[start+1:start+T+1]`. Thus each position is trained to predict the
next token. For logits \(z_t\) and target \(y_t\), the mean cross-entropy is
\(-\frac{1}{N}\sum_t \log \operatorname{softmax}(z_t)_{y_t}\).

## Repository layout

```text
tasks/
  data/       Dataset split, BPE data loading, and data tests
  model/      GPT, attention, Transformer components, generation, and tests
  tokenizer/  Character and BPE tokenizers, training/evaluation scripts, tests
  training/   Trainer, checkpointing, evaluation, plots, and training scripts
data/
  raw/        Source Tiny Shakespeare text
  processed/  Existing train and validation text splits
  tokenized/  Existing BPE and character tokenizer JSON files
checkpoints/
  shakespeare_1000_step/       Baseline best/latest checkpoints
  shakespeare_continuation/    Continuation best/latest checkpoints
outputs/
  shakespeare_1000_step/       Baseline-era plots and evaluation reports
  shakespeare_continuation/    Continuation plot and report
  final_demonstration/         Reproducible five-strategy sample output
  next_token_trace/            Full autoregressive next-token traces
```

Other top-level directories contain learning labs, a tokenization notebook,
and a dated smoke-test backup. They are retained; they are not required by the
main GPT path.

## Environment and installation

The verified project environment used Python 3.15.2, PyTorch 2.15.0+cpu,
Matplotlib 3.11.2, pytest 9.2.0, and Ruff 0.17.6. Runtime dependencies are in
[`requirements.txt`](requirements.txt); test and lint tools are in
[`requirements-dev.txt`](requirements-dev.txt). These files record the
versions observed in the project virtual environment; the install workflow
below was not tested in a clean environment.

From Windows PowerShell, at the repository root:

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python --version
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

If PowerShell cannot find the `py` launcher, install Python 3.15 and use its
interpreter to create the environment. The project can run on CPU. CUDA was
not available or verified in the audited environment.

Run commands from the repository root. Several data/tokenizer scripts use
paths relative to the current working directory.

## Data and tokenizer workflow

The supplied corpus is already split and the BPE tokenizer is already saved.
For normal evaluation and generation, use these artifacts without rebuilding
them:

```powershell
python -m tasks.data.prepare_bpe_data
```

To recreate processed splits or retrain a tokenizer, the corresponding scripts
are `tasks.data.prepare_dataset` and `tasks.tokenizer.train_bpe_tokenizer`.
**They write to the existing processed-data/tokenizer paths.** Only run them
when intentionally rebuilding those artifacts in a separate project copy;
they were not run during finalization.

The data split is chronological (90% train, 10% validation). BPE is trained
from the training text only. Whitespace is preserved by the tokenizer; unknown
characters map to `<UNK>` and cannot be exactly round-tripped. The supplied
training and validation splits both round-trip exactly with the saved BPE
vocabulary.

## Training configuration and checkpoints

| Setting | Baseline | Continuation |
|---|---:|---:|
| Updates | 1,000 (global steps 0–999) | 1,000 more (steps 1,000–1,999) |
| Batch size | 2 | 2 |
| Context / block size | 64 | 64 |
| Evaluation interval / batches per split | 50 / 10 | 50 / 10 |
| Learning rate | 0.0003 | 0.0003 |
| Optimizer | AdamW | AdamW, restored state |
| Maximum gradient norm | 1.0 | 1.0 |
| Layers / heads / width | 6 / 4 / 128 | 6 / 4 / 128 |
| Expansion / dropout / tied weights | 4 / 0.0 / yes | 4 / 0.0 / yes |

The trainer samples random windows, computes next-token cross-entropy,
backpropagates, clips gradients, updates with AdamW, and periodically estimates
train and validation loss. Checkpoints contain model state, optimizer state,
step, evaluation history, and configuration. The selected continuation
checkpoint is the best recorded validation-loss checkpoint (step 1850);
the latest checkpoint is step 1999.

The checkpoint history records validation losses of **3.6485** for the
baseline best at step 900 and **3.4863** for the selected continuation best
at step 1850. These are evaluation estimates from 10 random batches per split,
not full-dataset evaluations. The latest step's recorded validation estimate
is 3.6549, which is why latest and best are distinct.

Training scripts write into fixed experiment directories.
`tasks.training.continue_training` now checks both continuation checkpoint
destinations before setup and fails rather than overwriting either existing
file. In this artifact-bearing project tree the destinations already exist,
so the continuation command will intentionally stop. To run a new continuation
experiment, use an isolated copy with fresh checkpoint destinations; do not
move or delete the preserved artifacts merely to bypass the guard.

The baseline `tasks.training.train_gpt` entry point has the same fail-fast
protection for its best/latest checkpoint destinations. It also must be run
only in an isolated experiment copy when starting a new baseline run.

For reference, the implemented entry points are:

```powershell
python -m tasks.training.train_gpt
python -m tasks.training.continue_training
```

Both training commands write checkpoint and plot paths configured in their
source files; treat them as write operations and use only in a clean copy.
No training was performed as part of this release hardening.

## Evaluation

Full-dataset evaluation uses overlapping context windows and scores each
next-token target once. The default checkpoint is the selected continuation
best; another checkpoint can be provided with `--checkpoint`:

```powershell
python -m tasks.training.evaluate_full_dataset
python -m tasks.training.evaluate_full_dataset --checkpoint checkpoints/shakespeare_1000_step/best_checkpoint.pt
```

Generation evaluation records token-level unique-token ratio, repeated-trigram
ratio, and newline ratio. Those surface statistics can describe repetition or
variation, but do not measure meaning, grammar, or literary quality. Existing
reports are preserved. A new report path must be supplied if the default
destination already exists:

```powershell
python -m tasks.model.evaluate_generation_quality --output outputs/final_demonstration/new_evaluation.json
```

The existing 30-run continuation report has average unique-token ratios of
0.100 (greedy), 0.608 (temperature), 0.504 (top-k), 0.633 (top-p), and 0.392
(combined). The greedy repeated-trigram ratio is 0.816; the other strategy
averages range from 0.013 to 0.167. These are limited surface metrics on the
recorded prompts and seeds; greater token diversity is not evidence of better
text.
An older copy of the continuation report remains in
`outputs/shakespeare_1000_step/` with its original path; it was preserved.
New evaluations now route to the checkpoint's experiment folder and refuse
to overwrite existing report files.

## Text generation

The generation module supports greedy, temperature, top-k, top-p, and combined
sampling. After each token, the model uses at most the last 64 tokens as
context. Greedy selects the highest logit. Temperature rescales logits before
sampling. Top-k restricts candidates to the highest-scoring *k* tokens.
Top-p retains a probability nucleus. Combined sampling applies top-k then
top-p.

Run the interactive generator (defaults to the selected continuation
checkpoint) or the compact recorded demonstration:

```powershell
python -m tasks.model.generate_text
python -m tasks.model.run_final_demonstration
```

The demonstration uses seed 42, two prompts, and 24 new tokens per strategy.
It writes 10 examples to
[`outputs/final_demonstration/generations.json`](outputs/final_demonstration/generations.json)
and refuses to overwrite an existing file. To create another run without
changing the original, pass a new path:

```powershell
python -m tasks.model.run_final_demonstration --output outputs/final_demonstration/another_run.json
```

For a step-by-step comparison, run the next-token trace:

```powershell
python -m tasks.model.trace_next_token
python -m tasks.model.trace_next_token --prompt "ROMEO:" --max-new-tokens 10 --seed 42
```

The trace runs greedy, temperature (0.8), top-k (20), top-p (0.9), and
combined (temperature 0.8, top-k 20, top-p 0.9) decoding independently from
the same prompt. It records full final-position logits and probability vectors,
top candidates, selected-token probabilities, and the autoregressive context
update at every step. Sampling probabilities are reported after temperature
and filtering; greedy reports its raw softmax probability and separately labels
its deterministic argmax rule. It writes one text report per strategy plus
`comparison.txt` and `comparison.json` under
[`outputs/next_token_trace/`](outputs/next_token_trace/), refusing to overwrite
any existing report there.

Representative observed greedy output is:

> the the the the the the the the the the the the

Sampling produces different token sequences, but this small model still emits
repetition and malformed fragments. These examples are diagnostic, not a claim
of coherent Shakespeare-style generation.

## Tests and quality checks

With the virtual environment activated:

```powershell
python -m pytest -v
python -m ruff check .
python -m compileall -q .
```

The final verification run used `.venv`: **121 tests passed**, Ruff reported no
findings, and Python compilation succeeded.

## Reproducibility

The training entry points seed Python, NumPy, PyTorch CPU, and available CUDA
generators with seed 42, enable deterministic PyTorch algorithms, and record
the seed, hyperparameters, software versions, and device metadata in each new
checkpoint. New checkpoints also store Python, NumPy, CPU, and available CUDA
RNG states. Resume restores those states after model and optimizer setup, so a
same-environment interruption/resume follows the same random stream. A legacy
checkpoint without RNG state remains loadable but emits a warning and cannot
reconstruct its original random stream. Deterministic operations unsupported
by the active backend fail explicitly. The saved RNG states cover global
generators; any future explicitly-created local generators must also be saved.
Identical results across different PyTorch versions, platforms, or devices are
not guaranteed; CUDA training has not been exercised in this CPU environment.
The generation demonstration continues to reset its PyTorch sampling seed to
42 per prompt/strategy.

## Phase 13 baseline

The repository does not contain a formal `v1.0` Git tag. A fingerprinted
working-tree baseline and fair-comparison protocol are recorded in
[`experiments/phase13/README.md`](experiments/phase13/README.md) and
[`experiments/phase13/v1_baseline/metrics.json`](experiments/phase13/v1_baseline/metrics.json).
The full-validation loss is 3.572290 over 65,720 targets; the local CPU
reference is 195 generated tokens/second under the recorded benchmark
protocol. The earlier 97-test count predates 18 trace tests; six reproducibility
tests have since been added, bringing the current suite to 121 passing tests.

## Known limitations and future work

- The model is small (1.27M parameters) and uses a short 64-token context.
- Training used the included, relatively limited corpus and 2,000 total updates.
- Outputs can be repetitive, incoherent, or contain incomplete word fragments.
- Token-level diversity and repetition metrics do not establish semantic quality.
- Both training entry points safely refuse existing checkpoint destinations;
  neither provides a configurable output directory for a fresh experiment.
- Several learning-experiment modules are empty placeholders; they are not
  required for the implemented BPE/GPT workflow.
- Setup was verified against the existing virtual environment, not a clean
  installation.

Potential future work includes a larger and more varied corpus, longer
context, a larger model, a learning-rate schedule, stronger evaluation,
explicit training RNG-state persistence, a safe continuation/resume interface,
and GPU execution after dedicated validation. None of these changes is part
of this release-hardening work.
