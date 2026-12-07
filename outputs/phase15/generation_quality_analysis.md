# Phase 15.6 generation quality analysis

These metrics describe token repetition and diversity only.
They do not establish coherence, readability, relevance, or semantic quality.

## Repeated and unique token diagnostics

| Strategy | Model | Unique ratio | Repeated bigram | Repeated trigram | Mean chars | Continuity proxy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| greedy | v1 | 0.100000 | 0.863248 | 0.815789 | 69.33 | 0.080952 |
| greedy | candidate | 0.208333 | 0.675214 | 0.587719 | 60.67 | 0.147619 |
| temperature | v1 | 0.608333 | 0.051282 | 0.013158 | 67.83 | 0.106349 |
| temperature | candidate | 0.629167 | 0.059829 | 0.017544 | 64.17 | 0.081746 |
| top_k | v1 | 0.504167 | 0.170940 | 0.070175 | 63.50 | 0.253968 |
| top_k | candidate | 0.541667 | 0.166667 | 0.078947 | 61.33 | 0.147619 |
| top_p | v1 | 0.633333 | 0.055556 | 0.013158 | 66.50 | 0.073810 |
| top_p | candidate | 0.645833 | 0.042735 | 0.017544 | 67.50 | 0.024603 |
| combined | v1 | 0.391667 | 0.333333 | 0.166667 | 63.83 | 0.272222 |
| combined | candidate | 0.487500 | 0.205128 | 0.096491 | 59.50 | 0.222222 |

## Cross-seed diversity

Cross-seed Jaccard and sequence-similarity values are recorded in `generation_comparison.json`. Lower similarity indicates more seed-dependent variation; it does not establish that output is more coherent or useful.