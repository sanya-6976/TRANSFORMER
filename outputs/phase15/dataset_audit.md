# Phase 15.1 dataset audit

Raw corpus: `C:\Users\Sanya\OneDrive\Documents\PROJECTS\TRANSFORMER\data\raw\tinyshakespeare.txt`
Raw SHA-256: `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`
Train SHA-256: `4733e860c36f77983e1d3e4ae65a390d9a5c9d5bc006cd6dc0db58067f8b88ce`
Validation SHA-256: `706890f58d0eba1e9b67cce09fb4a6189f2604adcf4f64bc27a0a56b8f1d40b6`
Tokenizer SHA-256: `189ea167a9a4b952c98c6a62f9f524a811c8fbd8fde24e23a0d22408ed071787`

## Split
The original corpus was split chronologically into 90% training and 10% validation. It is the existing repository split and was not modified.

## Leakage
- Raw corpus exactly equals train plus validation: True
- Exact 64-character validation windows found in train: 0
- Validation windows checked: 111477
- Exact unique-line overlap: 31

## Independent test status
**BLOCKED.** No separate source corpus or held-out test partition exists. Re-splitting validation would not be independent.