# Require-read paired test: owner-provided terminal output

`paired_ttest.txt` transcribes the complete two-line output pasted by the owner.
It was not recomputed locally: neither input rollout file was supplied.

```bash
python -m scripts.paired_ttest \
  eval/rollout_scoring-p1-7b-data1000-step1000-newcode-validation-seed599/rollouts.jsonl \
  eval/rollout_scoring-p1-7b-require-read-validation-seed599/rollouts.jsonl \
  answer_f1
```

Training job 15097335; evaluation job 15224192 completed with exit 0:0 and elapsed
00:06:43 per the owner-provided sacct output. Model/training verification details
are from the project handoff, not locally inspected checkpoint files. Difference
is treatment minus baseline after averaging rollouts within each question.
Per project policy, this experiment line is closed without another run.
See docs/EXPERIMENT_RECORD.md for the full result and interpretation limits.
