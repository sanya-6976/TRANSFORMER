# Phase 14 multiseed candidate assessment

| Schedule | Seed 42 CE | Seed 43 CE | Seed 44 CE | Mean CE | Mean PPL | Range | Stddev |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| constant | 3.385083 | 3.388454 | 3.389839 | 3.387792 | 29.6006 | 0.004756 | 0.001997 |
| cosine | 3.390239 | 3.397100 | 3.395170 | 3.394170 | 29.7900 | 0.006862 | 0.002889 |

## Final decision: Experimental candidate

The selected schedule is `constant` because it has the lower three-seed mean validation cross-entropy.

This is not a v1.1 release decision: independent test evaluation and human generation-quality review remain required.

The original v1.0 checkpoint is unchanged.
