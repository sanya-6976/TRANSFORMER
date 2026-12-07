# Phase 13 experiment protocol

## Baseline identity

The repository has no Git tag identifying a released `v1.0`, and the working
tree was already dirty before Phase 13. Treat
[`v1_baseline/metrics.json`](v1_baseline/metrics.json) as a fingerprinted
working-tree/artifact baseline, not as proof of a formally released version.
It records the repository commit, pre-existing diff fingerprint, source-tree
fingerprint, checkpoint, tokenizer, datasets, and existing generation report.
The baseline directory is a reference; do not write candidate outputs there.

## Isolated run layout

- `v1_baseline/`: immutable measurements and artifact identities.
- `candidate_runs/<unique-run-id>/`: one candidate's code/config description,
  checkpoint, evaluation output, and benchmark output. Never reuse a run ID
  or write to the baseline/checkpoint/evaluation directories.
- Keep each run's checkpoint, evaluation, and generation output together so
  results cannot be mistaken for another candidate's.

The standard training entry points use fixed project checkpoint paths. For
the approved Phase 13.3 duration/schedule screening, use the isolated
[`run_phase13_experiment.py`](../../tasks/training/run_phase13_experiment.py)
runner and its candidate-specific output paths; do not redirect the standard
entry points to existing artifacts.

## Fair comparison protocol

1. Start each candidate from the same declared baseline checkpoint and record
   the candidate source/configuration, initialization, seed, and artifact
   hashes. Change one intended factor at a time; document any necessary
   coupled changes.
2. Keep the processed train/validation split, BPE tokenizer, vocabulary, and
   evaluation code fixed. Do not fit tokenizers or tune model weights against
   validation results. Phase 13.4 explicitly tunes decoding settings on
   held-out validation excerpts; report the tested settings and treat lexical
   reference scores as weak proxies, not semantic judgments. Select/report
   model checkpoints using the same full-validation token-weighted
   cross-entropy, where each next-token target is scored exactly once.
3. If training is later authorized, match optimizer updates and total tokens
   seen, batch size, context length, optimizer settings, and evaluation
   cadence. Use the same planned seed set for candidates and report every
   seed; do not compare a best-of-many candidate against a single baseline.
4. Compare generation with the same three prompts, seeds 42 and 123, 40 new
   tokens, and the same five strategy settings as the existing evaluation.
   Record continuations and unique-token, repeated-trigram, and newline
   metrics. These are diagnostic metrics, not semantic-quality measures.
5. Compare inference on the same CPU/device, software versions, thread count,
   prompt (`ROMEO:`), greedy decoding, and 40 generated tokens. Exclude model
   loading and tokenization, run three warmups and 15 timed trials, and report
   median and p90 latency and tokens/second. Avoid concurrent workloads.
6. Preserve baseline files. Use exclusive creation for reports and unique
   candidate directories; never silently replace a checkpoint or result.

## Reproducible training and resume

The training entry points use seed 42 for Python, NumPy, PyTorch CPU, and
available CUDA generators, enable deterministic algorithms, and store
environment/hyperparameter metadata with the checkpoint. Checkpoints include
all supported RNG states. On resume, restore them after data, model, and
optimizer setup; the resume test compares an interrupted run with an
uninterrupted run at the same scheduled checkpoint boundary.

Legacy checkpoints without RNG state remain readable but cannot provide exact
stream continuity; the loader warns and uses the caller's seeded process
state. The checkpoint helper captures global Python, NumPy legacy, PyTorch CPU,
and per-device CUDA RNGs; any future explicitly-created local generators must
be added to checkpoint state separately. Exact reproducibility is limited to a
matching software/device setup. The current CPU environment does not verify
CUDA execution.

Phase 13.1 performed no training, tokenizer fitting, or architecture change.
Phase 13.2 tests use only a tiny synthetic model; no project checkpoint was
trained or modified.

## Phase 13.3 — duration and learning-rate screening

The first screening round was limited to duration and schedule, as approved.
All candidates start from the same selected step-1850 continuation checkpoint,
including its optimizer state, and use seed 42, CPU execution, AdamW, batch
size 2, context length 64, the existing 6-layer/4-head/128-dimensional
architecture, and the unchanged BPE tokenizer and data splits. Each candidate
adds either 500 or 1,500 updates with either constant learning rate
(`3e-4`) or cosine decay. The cosine schedule warms up for 5% of its updates
and decays to 10% of the initial learning rate. Checkpoint/evaluation cadence
is 500 global steps with 10 stochastic batches; final comparison uses exact
full-validation token-weighted cross-entropy over 65,720 targets.

The legacy starting checkpoint has no RNG state. The runner records and emits
the loader warning; the four candidates therefore share the same seeded
process setup but are not an exact replay of the historical random stream.
Their recorded initial model-state fingerprints match.

| Candidate | Additional updates | Schedule | Full validation CE | Delta vs baseline | Training time | Greedy unique-token ratio | Greedy repeated-trigram ratio | Median CPU latency |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `continuation-500-constant-seed42` | 500 | Constant | 3.506892 | -0.065398 | 15.98 s | 0.075 | 0.877 | 0.1379 s |
| `continuation-500-cosine-seed42` | 500 | Cosine | 3.496677 | -0.075613 | 13.88 s | 0.125 | 0.816 | 0.1147 s |
| `continuation-1500-constant-seed42` | 1,500 | Constant | 3.385083 | -0.187207 | 37.58 s | 0.208 | 0.588 | 0.1030 s |
| `continuation-1500-cosine-seed42` | 1,500 | Cosine | 3.390239 | -0.182051 | 40.90 s | 0.283 | 0.465 | 0.1003 s |

The baseline full-validation CE is 3.572290. Increasing the continuation
duration lowered full-validation loss in this single-seed screening. At 1,500
updates, constant LR had 0.005156 lower validation CE than cosine, while
cosine had higher greedy token diversity and a lower greedy repeated-trigram
ratio. At 500 updates, cosine was slightly better on both full-validation CE
and these greedy diagnostics. Generation results for all five existing
strategies, all three prompts and both seeds, plus newline and other
repetition/diversity measurements, are retained in each candidate's
`generation_evaluation.json`. These surface metrics do not establish semantic
quality, and the one-seed differences do not establish a reliable winner.

Inference measurements used the existing greedy generator, prompt `ROMEO:`,
40 tokens, three warmups, and 15 timed trials on CPU with 10 threads. Treat
the local timings as descriptive only. The complete matrix took less than
the approved 30-minute wall-clock budget. Baseline checkpoint, tokenizer, and
processed-data hashes were verified unchanged after the runs.

Each candidate folder contains its configuration and source fingerprint,
latest/best checkpoint where available, training plot, full-validation
metrics, generation evaluation, inference benchmark, and combined JSON
report. No additional seeds, context/capacity, regularization, optimizer, or
architecture experiments were run; each requires the separately approved
follow-up round.

## Phase 13.4 — advanced decoding

The existing temperature, top-k, top-p, and combined sampling paths remain
the basis of generation. `generate()` now accepts optional repetition and
frequency penalties; their neutral defaults preserve prior behavior.
Repetition penalty uses the sign-aware logit transform on tokens previously
seen in the prompt or generated history. Frequency penalty subtracts the
configured coefficient multiplied by each token's count in that history.
Both are applied before the selected sampling strategy and its filtering.
Optional stop-token IDs are included in output; completed batch rows are
padded while the rest continue. Default stopping remains `max_new_tokens`.

The validation-only comparison used 26 settings, three newline-aligned
24-token prompts drawn from the existing validation split, their following
40-token references, two seeds (42 and 123), and 40-token generations:
156 runs total. It swept temperatures 0.6–1.2, top-k values 5–40, top-p
thresholds 0.70–0.95, four combined configurations, repetition penalties
1.05–1.20, frequency penalties 0.10–0.50, one combined-penalty setting, and
EOS/newline stopping. The full report and side-by-side samples are
[`report.json`](../../outputs/phase13_4/advanced_decoding/report.json) and
[`samples.txt`](../../outputs/phase13_4/advanced_decoding/samples.txt).

Quality comparisons include reference unigram/bigram multiset F1 and BPE
token LCS ratio, in addition to diversity and repetition metrics. The highest
mean reference bigram F1 was 0.0855 for combined sampling with repetition
penalty 1.1 and frequency penalty 0.25. It improved over the unpenalized
combined setting's 0.068, but the saved examples still contain malformed
fragments and do not support a semantic-quality claim. Frequency penalty
0.50 drove the mean unique-token ratio to 0.821 and repeated-trigram ratio to
zero, while its reference LCS ratio was only 0.204. This demonstrates why
diversity alone is not an output-quality criterion. The lexical metrics are
also weak proxies: plausible continuations can differ from the single
reference. No independent human ratings were collected.

The tokenizer reserves `<EOS>` at ID 3, but that ID appears zero times in the
training and validation splits. On the three validation prompts its raw
next-token probability was approximately `4.1e-6` to `2.0e-5`, ranked
551st–558th of 569 tokens; none of the six baseline combined samples emitted
it. EOS stopping therefore did not activate and should not be treated as a
trained termination signal. Stopping at newline did activate, producing
lengths 8, 3, 21, 40, 4, and 3 tokens; it often truncates Shakespeare-style
line-structured output and is not enabled by default.

## Phase 13.5 — GPU acceleration

The original CPU environment is Python 3.15.2 with PyTorch 2.15.0+cpu.
Because that environment has no CUDA build, GPU validation used a separate
`.venv-gpu` on Python 3.13.14 with the dependencies pinned in
[`requirements-gpu.txt`](../../requirements-gpu.txt): PyTorch 2.14.1+cu130,
NumPy 2.5.5, and Matplotlib 3.11.2. The NVIDIA GeForce RTX 4050 Laptop GPU
was detected with driver 581.86, CUDA runtime 13.0, compute capability 8.9,
and 6 GiB of VRAM. CUDA initialization, cuDNN availability, and a synchronized
CUDA matrix multiplication all succeeded.

The full benchmark is recorded in
[`gpu_benchmark.json`](../../outputs/phase13_5/gpu_benchmark.json). It safely
loaded the step-1850 continuation checkpoint with `weights_only=True`. The
1,271,481-parameter model and inputs were placed on the intended CPU and GPU
devices. CPU/GPU logits for the same validation input were within the
configured tolerance (`rtol=1e-4`, `atol=1e-5`), with maximum absolute error
`5.96e-6`. The checkpoint SHA-256 was identical before and after the
benchmark (`ff8c75dfeac30b7d5a8fb108ecdef81fe71c086c072d995024389c23e7d390f7`);
inference model states also remained
unchanged.

| Measurement | CPU | RTX 4050 | GPU/CPU result |
| --- | ---: | ---: | ---: |
| Greedy inference median, 40 tokens | 0.1259 s (317.6 tok/s) | 0.2381 s (168.0 tok/s) | 0.529x speedup |
| Training mean, fixed batch update | 0.02511 s (39.82 updates/s) | 0.02460 s (40.66 updates/s) | 1.021x speedup |

Inference used prompt `ROMEO:`, three warmups, and 15 synchronized timed
trials. Training used identical initialization and a fixed batch
(batch size 2, context length 64), five warmup updates, and 20 measured
updates. GPU peak PyTorch memory was 37.2 MiB allocated / 38.0 MiB reserved
during inference and 88.5 MiB allocated / 90.0 MiB reserved during training.
Windows process working-set samples were approximately 1.06 GiB after CPU
inference, 1.18 GiB after CPU training, and 1.45 GiB after GPU training; these
are whole-process samples, not device-specific host-memory measurements.

The laptop GPU fits this model comfortably, but it does not accelerate this
small model's single-sequence autoregressive inference: per-token launch and
synchronization overhead dominates. The short fixed-batch training run was
effectively tied, so it does not establish a meaningful training speedup.
These results do not predict larger-model or larger-batch performance. CPU
and GPU timings above use the same CUDA-capable Python/PyTorch environment;
the differing Python/PyTorch versions mean they should not be treated as a
direct comparison against the original CPU-only environment. No training
checkpoint, tokenizer, or dataset was written or modified.

## Phase 13.6 — performance optimization

The candidate comparison and profiler output are saved in
[`performance_report.json`](../../outputs/phase13_6/performance_report.json);
the repeatable runner is
[`benchmark_phase13_6.py`](../../tasks/training/benchmark_phase13_6.py).
The earlier `performance_report_first_pass.json` and
`performance_report_second_pass.json` are preserved run snapshots; their CUDA
profile aggregation was incomplete, so use the final report for profiling.
The selected checkpoint was loaded with `weights_only=True`. Its SHA-256,
the tokenizer hash, and both processed-data hashes were recorded; the
checkpoint hash was unchanged after the run. Candidate training steps updated
only throwaway in-memory models.

### Profile findings and retained change

CPU and CUDA profiles show repeated small matrix operations, layer
normalization, reshapes/transposes, and optimizer work. On the GPU, host-side
kernel-launch activity was prominent for this small model. The handwritten
attention path also separately creates the causal mask, applies `masked_fill`,
computes softmax, and materializes attention-weight products. Production
transformer blocks discard attention weights, so that path did unnecessary
work.

The retained optimization uses PyTorch scaled-dot-product attention (SDPA)
when the caller does not request attention weights. `TransformerBlock` and
`AttentionResidualBlock` use this path; direct `MultiHeadCausalAttention`
calls still return attention weights by default. No parameters, buffers,
checkpoint format, or model architecture changed.

| Device / measurement | Manual attention | SDPA | Change |
| --- | ---: | ---: | ---: |
| CPU inference median, 40 tokens | 147.34 ms | 114.76 ms | 1.28x faster |
| RTX 4050 inference median, 40 tokens | 251.14 ms | 171.13 ms | 1.47x faster |
| CPU training mean, batch 2 x 64 | 30.67 ms/update | 25.69 ms/update | 1.19x faster |
| RTX 4050 training mean, batch 2 x 64 | 29.45 ms/update | 19.53 ms/update | 1.51x faster |

Inference used `ROMEO:`, greedy decoding, three warmups, and 15 synchronized
trials. Training used the same checkpoint initialization, AdamW settings, and
batch shape, with five warmups and 20 measured updates. Across repeated GPU
runs the training speedup varied, so treat that figure as a short-run
measurement rather than a throughput guarantee. On a 64-token validation
input, SDPA's maximum absolute logit difference was `5.01e-6`, with identical
top-1 tokens at every position. The integrated CUDA check produced the same
top-1 agreement.
That separate post-integration check measured 214.15 ms manual versus
109.77 ms SDPA inference and 12.92 versus 10.99 ms/update for training; these
short-run timings vary with device state.

The SDPA candidate did not measurably reduce peak allocation for this model
(about 26.5 MiB during inference and 46.7 MiB during training). BF16 and FP16
autocast were slower than FP32 SDPA and used more memory, so mixed precision
was not retained. Caching positional IDs had no consistent gain and was not
retained. Vectorized CPU batching reduced isolated batch-construction time
from about 0.068 ms to 0.033 ms, but absolute savings were negligible beside
the full training-step time; GPU-resident sampling also failed to improve
end-to-end updates consistently, so the data loader was left unchanged.

The benchmark runs used Python 3.13.14, PyTorch 2.14.1+cu130, and the RTX 4050.
They are diagnostic measurements on this small model and do not establish
performance for larger contexts, models, or batches.

## Phase 13.7–13.8 — comprehensive evaluation and release assessment

The matched re-evaluation is recorded in
[`model_comparison.json`](../../outputs/phase13_7/model_comparison.json) and
[`comparison_report.md`](../../outputs/phase13_7/comparison_report.md). It
loaded the original checkpoint and all four Phase 13.3 candidate checkpoints
with `weights_only=True` and strict state-dictionary loading, then evaluated
each against the same BPE tokenizer and processed data. The validation metric
is token-weighted cross-entropy over all 65,720 next-token targets, scored
once each. Generation used the same three prompts, seeds 42 and 123, 40 new
tokens, and five existing strategy configurations, producing 150 matched
runs plus a same-seed repeat for each run.

| Model | Step | Current validation CE | Perplexity | Greedy unique-token ratio | Greedy repeated-trigram ratio | Combined unique-token ratio | Combined repeated-trigram ratio | CPU 40-token median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 1850 | 3.572290 | 35.5980 | 0.100 | 0.816 | 0.392 | 0.167 | 0.1198 s |
| 500 constant | 2350 | 3.506892 | 33.3445 | 0.075 | 0.877 | 0.454 | 0.092 | 0.1181 s |
| 500 cosine | 2350 | 3.496677 | 33.0056 | 0.125 | 0.816 | 0.537 | 0.079 | 0.1184 s |
| 1500 constant | 3000 | 3.420714 | 30.5912 | 0.233 | 0.588 | 0.571 | 0.061 | 0.1110 s |
| 1500 cosine | 3000 | **3.417260** | **30.4858** | 0.208 | 0.614 | 0.513 | 0.092 | 0.1207 s |

Within this fresh, consistently executed matrix, `continuation-1500-cosine-seed42`
has the lowest full-validation cross-entropy and is the provisional selection
by that single criterion. The 1,500-update constant candidate has somewhat
stronger measured generation diversity/repetition diagnostics, while the
cosine candidate has a marginally lower validation loss. These are surface
metrics, not semantic-quality evidence. Same-seed repeated generations were
identical; stochastic strategies differed across seeds. Inference timings
show no reliable speed advantage for the selected candidate.

**Resolved validation discrepancy:** the original Phase 13.3 reports recorded
the in-memory/latest model used after the training loop, not the saved best
checkpoint. The historical 1,500-update candidates differed from their saved
best artifacts because those runs continued for 500 more global updates than
the saved best step. The latest and report values reproduce exactly:
3.385083 constant and 3.390239 cosine. Re-evaluating the saved best artifacts
gives 3.420714 and 3.417260. The 500-update latest and best states are identical
at step 2350, so those scores reproduce unchanged. See
[`phase14_evaluation_discrepancy.json`](../../outputs/phase14_1/evaluation_discrepancy.json)
for hashes and matched reruns.

The selected checkpoint remains an experiment; **a Version 1.1 release is not
justified**. All candidates use one training seed and were selected using the
same validation split. There is no independent held-out test evaluation or
human generation-quality review. The repository has no formal `v1.0` Git tag.
Checkpoint files were hash-checked before and after the evaluation; no
checkpoint, tokenizer, or dataset was modified or promoted.

## Phase 14 — discrepancy hardening and multiseed validation

### Phase 14.1–14.2

The discrepancy in the 1,500-update reports is resolved. Historical reports
scored the in-memory/latest model after training, while [the earlier
comprehensive runner](../../outputs/phase13_7/comparison_report.md) loaded the
saved best checkpoint. The exact latest checkpoint now reproduces every
historical 1,500-update full-validation score. The two 500-update latest/best
states are identical. See
[`evaluation_discrepancy.json`](../../outputs/phase14_1/evaluation_discrepancy.json).

The shared full-validation evaluator now restores the caller's original
training/evaluation mode in `finally`, so evaluation cannot leave a model
silently changed. Focused tests cover model-mode restoration and flat/nested
candidate checkpoint configurations.

### Phase 14.3–14.5

The 1,500-update constant and cosine configurations were repeated at seeds
43 and 44 from the unchanged step-1850 baseline. Seed-42 values are the
matched latest-model values from the existing seed-42 reports.

| Schedule | Seed 42 CE | Seed 43 CE | Seed 44 CE | Mean CE | Range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Constant | 3.385083 | 3.388454 | 3.389839 | 3.387792 | 0.004756 |
| Cosine | 3.390239 | 3.397100 | 3.395170 | 3.394170 | 0.006861 |

The constant schedule has the lower three-seed mean and smaller range. It is
the candidate supported by the present validation evidence. It has not passed
independent test evaluation or human generation-quality review.

**Phase 14 release decision: Experimental candidate.** Improvements exist and
the validation-loss direction is consistent across three seeds, but that is
not sufficient to release v1.1. Retain v1.0 unchanged. Keep the candidate
isolated until independent test evaluation and human quality assessment are
completed.
