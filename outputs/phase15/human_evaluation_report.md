# Phase 15 Human Evaluation Report

## 1. Purpose and methodology
This report records the completed 30-comparison human evaluation of v1.0 and the Phase 14 experimental candidate.

The comparisons use the existing Phase 15 blind package metadata for prompt, strategy, seed, and anonymous A/B outputs.

## 2. Evaluation status
**Status: COMPLETED**

**Evaluation type: UNBLINDED HUMAN EVALUATION**

The identity key was revealed during the evaluation process.
These ratings must not be described as a fully blind evaluation.
The original blind package and identity key remain unchanged.

## 3. Identity mapping
- v1.0: protected original checkpoint
- Phase 14 candidate: constant 1,500-update latest checkpoint

## 4. Preference results

| Preference | Count | Percentage |
| --- | ---: | ---: |
| v1.0 | 9 | 30.00% |
| Phase 14 candidate | 3 | 10.00% |
| Tie | 18 | 60.00% |
| Cannot decide | 0 | 0.00% |

## 5. Quality results

| Rating | Count | Percentage |
| --- | ---: | ---: |
| Very poor | 0 | 0.00% |
| Poor | 27 | 90.00% |
| Average | 3 | 10.00% |
| Good | 0 | 0.00% |
| Excellent | 0 | 0.00% |

## 6. Individual comparison results

| Comparison | Strategy | Seed | A/B preference | Resolved preference | Quality | Reason |
| --- | --- | ---: | --- | --- | --- | --- |
| BLIND-001 | greedy | 42 | Tie | Tie | Poor | No additional reason provided |
| BLIND-002 | greedy | 123 | Tie | Tie | Poor | Both outputs are repetitive and incoherent. |
| BLIND-003 | temperature | 42 | B | v1.0 | Average | No additional reason provided |
| BLIND-004 | temperature | 123 | B | v1.0 | Average | No additional reason provided |
| BLIND-005 | top_k | 42 | A | v1.0 | Poor | No additional reason provided |
| BLIND-006 | top_k | 123 | Tie | Tie | Poor | No additional reason provided |
| BLIND-007 | top_p | 42 | B | v1.0 | Poor | No additional reason provided |
| BLIND-008 | top_p | 123 | A | v1.0 | Poor | No additional reason provided |
| BLIND-009 | combined | 42 | A | Phase 14 candidate | Poor | No additional reason provided |
| BLIND-010 | combined | 123 | Tie | Tie | Poor | No additional reason provided |
| BLIND-011 | greedy | 42 | Tie | Tie | Poor | No additional reason provided |
| BLIND-012 | greedy | 123 | Tie | Tie | Poor | No additional reason provided |
| BLIND-013 | temperature | 42 | Tie | Tie | Poor | No additional reason provided |
| BLIND-014 | temperature | 123 | A | Phase 14 candidate | Poor | No additional reason provided |
| BLIND-015 | top_k | 42 | Tie | Tie | Poor | No additional reason provided |
| BLIND-016 | top_k | 123 | Tie | Tie | Poor | No additional reason provided |
| BLIND-017 | top_p | 42 | A | v1.0 | Poor | No additional reason provided |
| BLIND-018 | top_p | 123 | Tie | Tie | Poor | No additional reason provided |
| BLIND-019 | combined | 42 | A | Phase 14 candidate | Poor | No additional reason provided |
| BLIND-020 | combined | 123 | B | v1.0 | Poor | No additional reason provided |
| BLIND-021 | greedy | 42 | Tie | Tie | Poor | No additional reason provided |
| BLIND-022 | greedy | 123 | Tie | Tie | Poor | No additional reason provided |
| BLIND-023 | temperature | 42 | Tie | Tie | Poor | No additional reason provided |
| BLIND-024 | temperature | 123 | A | v1.0 | Average | No additional reason provided |
| BLIND-025 | top_k | 42 | Tie | Tie | Poor | No additional reason provided |
| BLIND-026 | top_k | 123 | Tie | Tie | Poor | No additional reason provided |
| BLIND-027 | top_p | 42 | Tie | Tie | Poor | No additional reason provided |
| BLIND-028 | top_p | 123 | Tie | Tie | Poor | No additional reason provided |
| BLIND-029 | combined | 42 | A | v1.0 | Poor | No additional reason provided |
| BLIND-030 | combined | 123 | Tie | Tie | Poor | No additional reason provided |

## 7. Key observations
- v1.0 received more preferences than the candidate.
- The 60% tie rate makes the preference difference unsuitable for exaggeration.
- 27 of 30 outputs were rated poor.
- 3 of 30 outputs were rated average.
- No output was rated good or excellent.

## 8. Limitations
- The identity key was revealed, so the evaluation was unblinded.
- The 30 records do not establish general language-model superiority.
- No independent test set is available.
- No statistical significance is claimed.
- Poor absolute quality ratings indicate that neither model has convincing quality in these comparisons.

## 9. Implications for model release
The candidate remains experimental. The human evaluation does not resolve the missing independent-test requirement or establish general semantic quality.

## 10. Final recommendation
**D — RELEASE DECISION BLOCKED BY MISSING EVIDENCE**
