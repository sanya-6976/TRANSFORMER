# Phase 14.1 evaluation discrepancy

The historical reports score the in-memory/latest model.
The Phase 13.7 comparison initially scored saved best checkpoints.

| Candidate | Historical report CE | Latest step/CE | Best step/CE | Historical matches |
| --- | ---: | --- | --- | --- |
| `continuation-1500-constant-seed42` | 3.385083 | 3350 / 3.385083 | 3000 / 3.420714 | latest |
| `continuation-1500-cosine-seed42` | 3.390239 | 3350 / 3.390239 | 3000 / 3.417260 | latest |
| `continuation-500-constant-seed42` | 3.506892 | 2350 / 3.506892 | 2350 / 3.506892 | latest |
| `continuation-500-cosine-seed42` | 3.496677 | 2350 / 3.496677 | 2350 / 3.496677 | latest |
