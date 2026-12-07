# Phase 15 independent evaluation and generation quality validation

## 15.1 Dataset audit
- Independent test: **BLOCKED**
- Existing split: chronological 90/10
- Exact 64-character validation windows in training: 0

## 15.2–15.3 Validation comparison
| Model | CE | PPL | Tokens | Runtime (s) |
| --- | ---: | ---: | ---: | ---: |
| v1.0 | 3.572290 | 35.5980 | 65720 | 5.1622 |
| Candidate | 3.385083 | 29.5204 | 65720 | 5.0803 |

Candidate minus v1.0 cross-entropy: -0.187207 (-5.241%)

## 15.4–15.6 Controlled generation
All five existing strategies were compared using three prompts and seeds 42 and 123, with 40 generated tokens per run.
Human review remains awaiting real judgments.

## 15.7 Evidence table

| Finding | Classification | Evidence |
| --- | --- | --- |
| Dataset split integrity | Verified | Chronological 90/10 split exactly reconstructs raw corpus; 0 exact 64-character validation windows overlap training |
| Independent test availability | Blocked | No separate corpus or genuinely independent held-out partition exists |
| v1.0/candidate validation comparison | Promising but provisional | Candidate CE 3.385083 versus v1.0 3.572290 on the existing validation set |
| Controlled generation | Verified | 30 runs per model across 5 strategies, 3 prompts, and 2 seeds |
| Automatic repetition/diversity | Verified diagnostic | Candidate improves greedy repetition metrics, but several sampling metrics vary |
| Human blind evaluation | Blocked by missing participation | Blind package and template prepared; no ratings collected |
| Phase 13.6 SDPA performance | Verified | Existing Phase 13.6 evidence is preserved; it is not semantic quality evidence |
| Release qualification | Blocked | Independent test and human review remain mandatory |

## 15.8 Recommendation
**D. Release decision blocked by missing evidence.**

The candidate remains experimental until independent test evaluation and human blind review provide evidence outside the existing validation dataset.

## Human evaluation update

- Status: **COMPLETED**
- Evaluation type: **UNBLINDED HUMAN EVALUATION**
- v1.0 preferred: 9 (30%)
- Phase 14 candidate preferred: 3 (10%)
- Ties: 18 (60%)
- Poor quality: 27 (90%)
- Average quality: 3 (10%)

The identity key was revealed during evaluation, so this must not be described as fully blind. The original blind package remains unchanged.

Human evaluation does not resolve the missing independent-test requirement. The release recommendation remains:

**D. Release decision blocked by missing evidence.**
