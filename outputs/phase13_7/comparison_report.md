# Phase 13.7–13.8: Comprehensive evaluation and assessment

## Comparison table

| Model | Step | Val CE | Val PPL | Greedy unique | Greedy repeated trigrams | Combined unique | Combined repeated trigrams | Combined cross-seed similarity | CPU 40-token median (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original (step 1850) | 1850 | 3.5723 | 35.60 | 0.100 | 0.816 | 0.392 | 0.167 | 0.283 | 0.1198 |
| 500-constant | 2350 | 3.5069 | 33.34 | 0.075 | 0.877 | 0.454 | 0.092 | 0.392 | 0.1181 |
| 500-cosine | 2350 | 3.4967 | 33.01 | 0.125 | 0.816 | 0.537 | 0.079 | 0.383 | 0.1184 |
| 1500-constant | 3000 | 3.4207 | 30.59 | 0.233 | 0.588 | 0.571 | 0.061 | 0.433 | 0.1110 |
| 1500-cosine | 3000 | 3.4173 | 30.49 | 0.208 | 0.614 | 0.513 | 0.092 | 0.358 | 0.1207 |

Generation averages cover three fixed prompts and seeds 42/123. The same prompts and decoding parameters were used for each checkpoint. Surface metrics are diagnostics, not semantic-quality scores.

## Selection

Selected experiment by minimum full-validation CE: `continuation-1500-cosine-seed42` (`C:\Users\Sanya\OneDrive\Documents\PROJECTS\TRANSFORMER\experiments\phase13\candidate_runs\continuation-1500-cosine-seed42\best_checkpoint.pt`). CE 3.417260; perplexity 30.4858; delta vs original -0.155030.

The other 1,500-update schedule is close in validation loss and shows stronger greedy diversity/repetition diagnostics. The validation advantage alone is not enough to establish a robust release winner.

## Matched sample: dialogue prompt, combined strategy

Prompt: `And you, good sir! Pray, have you not a daughter`

**Seed 42:** `s,
Sor that I a be and the me wenice of s
Bor and and and to c`
**Seed 123:** ` s
For the to be and achat of the to my par w
I fit and be g`

## Version 1.1 assessment

**Not justified by the current evidence.** The selected candidate improves validation loss, but all model candidates were trained with one seed and selected on the validation split. There is no independent held-out evaluation or human assessment of generated text, and repetition/fragmentation remain visible. Keep the checkpoint experimental; require multi-seed confirmation and quality review before a release decision.

## Compatibility and integrity

All five checkpoints loaded strictly with vocabulary size 569; architecture and tokenizer matched. Checkpoint hashes were checked before and after evaluation. No checkpoint was overwritten or promoted.

Detailed per-prompt/per-seed generations, repeatability results, checkpoint hashes, validation scores, perplexity, and run settings are in `model_comparison.json`.
