# Validation of the simulation tooling repair

Baseline: `c0c15fd`. This repair changes only the diagnostic runner, analyzer,
CARC wrapper metadata arguments, tests, reports, and derived scores. It does not
change backend inference, prompts, reward, weights, browser behavior, or training.
No CARC job was submitted and no model inference was rerun.

- Full baseline suite: **164 passed**, one existing Starlette/httpx deprecation
  warning, 5.15s.
- New regression tests were run before implementation: **14 failed, 4 passed**,
  demonstrating the endpoint, config guard, scoring, classification, report,
  and derived-output defects. Additional read-header edge tests were each
  observed failing before their corresponding fixes.
- Final focused suite: **24 passed**.
- Final full suite: **188 passed**, the same existing warning, 4.51s.
- Independent read-only review found one additional paragraph-body `[error]`
  false positive. A failing regression reproduced it; error classification and
  evidence scoring now use result headers. Reviewer confirmed the correction.
- Real 140-row analysis was run twice: automated report and derived JSONL are
  byte-identical across runs. No raw input, historical source snapshot, manual
  report, or browser report changed during either generation.
- All six original evidence SHA-256 hashes still match the historical audit.
- Derived JSONL: 140 unique probes, 80 explicit gold Answer F1 values; original
  75 stored Answer F1 values preserved, five failed gold answers explicitly zero.
  Failure-inclusive mean remains **0.17658364126881815**.
- `yes_no-06` evidence F1 changes **0 -> 1**, using the successful returned p_1.
  Empty gold/predicted evidence may still score 1 without a read; the report
  explicitly does not call this evidence score a read-usage rate.
- All 140 rows still lack historical run_config. No provenance was invented.
- Resume tests use the real runner/corpus over controlled no-match probes:
  a changed endpoint succeeds without duplicating rows; changed model,
  temperature, token budget, adapter bytes, or question content is rejected;
  every prior record is checked; legacy continuation needs an explicit flag.
- `bash -n scripts/carc_run_user_simulation.sh` and `git diff --check` passed.

Local adapter fingerprinting requires --checkpoint (the CARC wrapper supplies
it). Without that option weights remain unverified and a warning is emitted.
The base model is a declared identifier, not a verified remote weight digest.
Current file/source fingerprints do not establish that a remote server actually
loaded those bytes or reproduce an entire software/hardware environment.
