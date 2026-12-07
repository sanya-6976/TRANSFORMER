# Isolated candidate runs

Create one uniquely named child directory per candidate. The approved
Phase 13.3 screening runner creates isolated directories for the fixed
duration/schedule matrix:

- `continuation-500-constant-seed42`
- `continuation-500-cosine-seed42`
- `continuation-1500-constant-seed42`
- `continuation-1500-cosine-seed42`

Run one candidate at a time from the repository root with
`.\.venv\Scripts\python.exe -m tasks.training.run_phase13_experiment
--updates 500 --schedule constant` (substitute the approved values above).
The runner refuses to reuse an output directory and checks the baseline
checkpoint, tokenizer, and data hashes before training. Each directory
contains its configuration, checkpoint(s), training plot, full-validation
metrics, generation evaluation, inference benchmark, and combined JSON
report.

The candidates continue from the same selected step-1850 checkpoint and
restored optimizer state. That historical checkpoint has no RNG state; all
candidates therefore use the same seeded process setup, not an exact replay
of its original random stream. See [`../README.md`](../README.md) for the
controlled-comparison protocol and scope exclusions. Do not use the fixed-path
training entry points for candidate runs.
