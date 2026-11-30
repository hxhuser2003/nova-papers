# User simulation execution ledger — 2026-11-29

Current status: all 140 inputs recorded; one local whitespace block, 139 primary submissions. Earlier interruption entries below are retained as historical checkpoints.

## Initial segment and interruption checkpoint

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

## Continuation after owner restored the demo

- Reread the updated plan; §8b adds typos/run-on phrasing. Ten gold-preserving typo probes were added before execution, making 140 total inputs. The first 80 were retained unchanged; the restored endpoint ran the remaining 60. All are recorded; one whitespace-only input is locally blocked, so there are 139 primary submitted requests.
- Ruling: retain both endpoint segments but do not interpret cross-segment differences as a controlled experiment. A separate agent committed production read normalization (`47c55ac`) and later moved the trace (`76077e5`) while this diagnosis was in progress. No deployment version is visible; cost if ignored: false attribution to phrasing/read behavior. This continuation did not author those behavior changes.
- All 20 explicit A/B session turns selected the target; all ten vague third turns selected `1909.02304`. Attached citation modal checks in sessions 1 and 10 opened the current B title. This is bounded evidence, not a universal isolation/faithfulness guarantee.
- Full UI consistency audit: 140 unique primary IDs; planned question and rendered user question agree after normal whitespace handling; recorded final answer equals the rendered assistant answer. `input_edge-09` required textContent rather than whitespace-collapsing innerText to verify all 4,000 submitted characters. No resubmission was used for that recovery.
- A validation-only supplementary repetition of input_edge-02 reproduced `[object Object]`; it is excluded from the primary 140. It was used to save the visible error screenshot. No extra model call was needed for this validator rejection.
- HTML/script probes produced no img/script elements in user bubbles and no observed alert. This is no general XSS verdict. Pure whitespace did not submit and is not a service failure.
- Offline local routing matches all 137 eligible browser routing outcomes; exclude the service-503, server-rejected overlength request, and locally blocked whitespace input. Two padded explicit-title inputs reproduce misrouting locally. Deterministic repetitions are debugging checks, not independent statistical evidence.
- Current analyzer verification: 5/5 focused tests passed. Final independent artifact/code review requested before this continuation's diagnostic-only commit.

## Final review and verification

- Fresh independent reviewer verified all 140 IDs, raw-page correspondence, shared scores, unchanged first-80 prefix, routing/session claims, and both padded-title reproductions. No Critical finding. Reviewer declined to infer deployment hashes, true read success, judge/format causes, universal security/isolation, or reading causality; the report leaves all of these unclaimed.
- Final Ruling: re-grade the partial-error scoring issue from Minor to Important for the reusable diagnostic harness, since interrupted streams with valid partial tokens could bias future correctness conclusions. Current run statistics are unchanged because all seven errors have blank answers. Cost if uncorrected: false positive F1 on failed requests.
- Final: fixed failed partial-answer scoring in the diagnostic analyzer only — `test_partial_answer_on_failed_stream_scores_zero` failed at 1.0 versus required 0.0, then passed after gating the shared scorer on completion without a page error. Full focused suite 6/6; summaries regenerated, git diff whitespace check clean.
- The reviewer's historical-ledger wording note was already superseded by the new current-status header and explicit continuation section; this final receipt records 140/140 completion and review. The old 80/130 interruption snapshot remains deliberately labeled history.
- CSV output uses LF line endings so generated rows pass git diff --check; no measurement values changed.
- Final scope: diagnostic report/results, analyzer, and focused analyzer test only. Separate existing production commits and unrelated `docs/INTERVIEW_PREP_STYLE.md` are not staged by this continuation.
