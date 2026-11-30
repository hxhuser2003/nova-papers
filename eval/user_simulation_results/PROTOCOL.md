# User simulation execution ledger — 2026-11-29

- Binding brief: `docs/USER_SIMULATION_TEST_PLAN.md`, reread after both user updates on 2026-11-29.
- Source checkout at start: `7f20244c31ac5ecf2a14fa9621e9bd16eef34a09`, main. Runtime commit is not observable from browser UI; matching source/runtime is not assumed.
- Protected production files, prompts, and portfolio are not modified.
- User explicitly selected signed-in browser interaction. No direct API calls or notebook execution in this run. Initial tunnel health preflight failed with connection reset; no question was sent over that tunnel.
- Every non-session probe reloads the app; the ten multi-turn sessions retain UI state for their three turns. Sequential only. Existing user conversation was excluded from measurements.
- Observations are persisted after EACH question in a JSONL file, first in the computer-use tool's writable workspace, then copied here at checkpoints. No raw SSE is claimed.
- `latency_upper_s` measures submit-click start through completion observation, includes browser automation overhead; it is not server latency or model token latency. `latency_first_observation_s` is a second UI timing bound, not first-token latency.
- Ruling: longest gold paragraphs are selected against the actual 150-word truncation in `QasperCorpus.search`, rather than the plan's outdated 50-word description. A long gold paragraph is only a heuristic, not proof a read is required.
- Ruling: compound probes use the only three same-paper pairs in the fixed 40-question sample, with order/wording repetitions to reach ten. Unanswerable probes repeat the only five all-unanswerable gold items. Repeated source items are not independent evidence or training-effect estimates.
- Ruling: vague questions have no answer-specific gold; an unrelated fixed-sample answer would be invalid as a score. They remain qualitative robustness probes.
- `rounds_observed` counts only action labels, including ambiguous retry labels. `status_count` also includes paper selection/queue labels, per plan proxy. Neither is represented as an exact internal model-call count.
- `Reading "title"` means paper selection, never a paragraph read. `Reformatting response…` remains judge-or-format-error, without an invented split.
- Analyzer tests: first failed because new diagnostic module did not exist; after implementation 3/3 passed. Tests cover UI/SSE distinction, misroute isolation, and compound scoring as average component F1 rather than alternative references.
- Ruling (before full_read execution): only four fixed-sample questions have gold evidence longer than the actual 150-word cutoff. Repeat those four with explicit metadata to reach ten probes, rather than mislabel six shorter paragraphs as requiring full read. Cost: this category has only four independent source items and cannot support strong significance claims.
- Endpoint interruption checkpoint: 80/130 unique primary inputs verified against rendered questions and answers; 50 unrun inputs recorded in `resume.json`, starting at `adversarial-01`. Demo showed 503 then proxy 404. No automatic server restart or replacement endpoint was attempted. Awaiting owner's new URL.
- Analyzer follow-up RED→GREEN: include failed trajectories in primary read-group denominators; identify malformed read-argument shape without asserting tool success; yes/no format compliance distinct from F1. Five focused tests pass.
- Primary raw JSONL retains each initial/final rendered page state; it is not a raw SSE capture. Source routing cross-check is separately labeled offline and does not substitute for pending browser tests.
- No production behavior changes, commit, or push at this incomplete checkpoint. Final full-run review remains pending with the unrun categories.
