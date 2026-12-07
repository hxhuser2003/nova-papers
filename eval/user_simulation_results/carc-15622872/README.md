# CARC user simulation evidence: job 15622872

Immutable input snapshots from the owner's `user-simulation-15622872.tar.gz`.
The supplied archive omitted `docs/USER_SIMULATION_FINDINGS.md`; the reviewed
report is [in docs](../../../docs/USER_SIMULATION_FINDINGS.md). Files under
`backend/` and `scripts/` in this folder are historical source evidence, not
production implementations or recommended report generators.

- Slurm: `COMPLETED`, `0:0`, `00:32:33` (owner-provided terminal output).
- The log resumes 30 prior rows, then records probes 31–140. The first 30
  rows' producing job/configuration is not established by this bundle.
- Resubmission: `sbatch work/carc_resume_user_simulation.sh checkpoints/p1-data1000-step1000 p1-data1000-step1000 Qwen/Qwen2.5-3B-Instruct`.
- Original job 15224190 used the same checkpoint alias and failed on the
  first compound probe. Before the successful resubmission, only the
  compound scoring diff from `e0b3bfe` was applied to the runner. Report
  generation was deferred in the job wrapper. Pre/post CARC tests: 154 passed.
- CARC's HEAD was `f1ae349` with staged/unstaged changes. Do not describe this
  as a clean main run: the corpus snapshot is the `47c55ac` blob, and the
  runner is the `e0b3bfe` blob. The bundle has no checkpoint weights or
  corpus files, and no row contains `run_config`.
- `audit-summary.json` records SHA-256 hashes of the six supplied files.
  Recompute with `python eval/user_simulation_results/carc-15622872/audit.py`
  from the repository root. This uses only the standard library, the
  repository's existing Answer F1 function, and the captured analyzer's
  classification function. It never invokes that analyzer's `main()`.
- The audit validates identities/questions and recomputes every stored F1;
  it includes missing answers as zero across all 80 gold-bearing probes.
  Original symptom bucket membership is preserved without endorsing its
  descriptions or `PROPOSALS`. The reviewed report supplies that distinction.
