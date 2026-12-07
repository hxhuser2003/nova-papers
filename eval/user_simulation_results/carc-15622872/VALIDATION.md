# Validation of the documentation/evidence update

Local checkout baseline: `d89b674` (same as fetched origin/main before this update).
Environment: isolated Python 3.14 environment using the runtime dependency ranges
in `pyproject.toml`; no training/GPU dependency installation was required.

- Before documentation edits: `python -m pytest -q` — **164 passed**, 1 warning,
  5.74s.
- After documentation edits: `python -m pytest -q` — **164 passed**, 1 warning,
  4.82s.
- Warning in both runs: Starlette deprecates httpx in its TestClient; unchanged
  production code, no failed test.
- `python eval/user_simulation_results/carc-15622872/audit.py` passed: 140 unique
  matching questions, 523 captured step outputs, all 75 stored Answer F1 values
  independently reproduced, all 80 gold-bearing probes included in mean 0.1765836413.
- All six captured source/data/log SHA-256 hashes verified.
- Browser report is byte-for-byte identical to the previous main report.
- Bundled corpus and runner byte-match the 47c55ac and e0b3bfe historical files.
- No production backend, frontend, scripts, tests, or dependency file changed.
- `git diff --check` passed for the report update.
- Independent read-only review checked all eight proposal buckets, raw examples,
  category numbers, and provenance limitations; no actionable draft issue remained.

This does not run inference, verify checkpoint bytes or the absent CARC corpus,
recompute the unsupplied 7B paired-test inputs, or retest post-fix main behavior.
