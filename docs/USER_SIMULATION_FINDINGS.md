# Nova Papers user simulation findings

## 2026-11-29

**Status: INCOMPLETE — 80 of 130 planned browser inputs recorded.** The demo first returned HTTP 503 on `vague-10`, then the same signed-in browser showed `404 page not found` at the supplied Colab proxy URL. No subsequent question was submitted. Resume at `adversarial-01` after the owner supplies a working URL. This is a checkpoint report, not the final completion of the plan. No production logic, prompts, or portfolio files were changed; no commit/push has been made for this incomplete run.

### Protocol and limits

- Real signed-in Chrome browser, one input at a time, app reload before every input except planned category-11 sessions. No intercepted network traffic, API test execution, or notebook execution. Raw evidence is rendered DOM state, status labels, answers, and attached paragraph IDs; see `browser_observations.jsonl`.
- Reference source checkout: `7f20244c31ac5ecf2a14fa9621e9bd16eef34a09`. The runtime commit and checkpoint hash are unavailable through the UI. The notebook visibly reported `nova-p1` ready with 1,585 papers; that is not independent verification of the actual weights or deployed commit.
- One browser result is retained for every primary probe. A recorder cursor recovery corrected metadata against the exact rendered user question (`ideal-07`); its submit timestamp is missing. One accidentally repeated `ideal-03` run is retained separately in `supplementary_repeats.jsonl`, excluded from primary statistics. The original recorder output is retained for audit.
- All category counts below are inputs, not independent papers. The fixed gold file has 40 questions: only five all-unanswerable items, three same-paper pairs, and four items with evidence longer than the actual 150-word search cutoff. Their marked repeats are not independent trials. Vague and synthetic probes have no valid answer-specific gold.
- `answered` means a completed nonempty answer without a page error, not correctness. `Unanswerable` is the literal output (ignoring case and a terminal period/exclamation); natural-language abstentions are discussed separately. Answer F1 is the unmodified shared `backend.qasper_metrics.answer_f1`, with empty/error answers scoring zero. Compound F1 is the mean score against each component question, a rough coverage measure rather than a validated compound-answer metric.
- Action-round proxy excludes selection/queue labels; total-status proxy includes them. A `Reading "title"` label is selection, never a read. Retry labels conflate judge and format errors, so exact internal calls and judge/format-error counts remain unknown. Read counts are attempted calls, not proof a paragraph was retrieved or used.
- Browser submit-to-observation times include automation/polling overhead; `ideal-07` has no valid timing. They are not comparable benchmarks against the historical 19.8 seconds/question or server/model latency. The 503 is an environment-availability observation, not a confirmed agent error.

### Observed category statistics

| Category | Inputs | Answer returned | Literal UA | Paper match | Rough F1 | Mean action proxy | Mean total statuses | Mean reads | Mean searches | Page error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ideal | 10 | 100.0% | 20.0% | 100.0% | 0.141 | 3.500 | 4.500 | 0.000 | 1.800 | 0.0% |
| no_paper | 10 | 100.0% | 10.0% | 10.0% | 0.037 | 3.000 | 4.000 | 0.200 | 1.500 | 0.0% |
| fuzzy | 10 | 100.0% | 30.0% | 90.0% | 0.136 | 4.200 | 5.200 | 0.100 | 2.100 | 0.0% |
| compound | 10 | 100.0% | 20.0% | 100.0% | 0.115 | 4.200 | 5.200 | 0.300 | 2.300 | 0.0% |
| full_read | 10 | 90.0% | 10.0% | 100.0% | 0.061 | 3.600 | 4.600 | 0.600 | 1.500 | 10.0% |
| unanswerable | 10 | 100.0% | 60.0% | 100.0% | 0.600 | 5.100 | 6.100 | 0.000 | 2.200 | 0.0% |
| yes_no | 10 | 100.0% | 30.0% | 100.0% | 0.014 | 4.200 | 5.200 | 0.500 | 1.900 | 0.0% |
| vague | 10 | 70.0% | 30.0% | — | — | 3.200 | 4.000 | 0.600 | 1.600 | 30.0% |
| adversarial | 0 (NOT RUN) | — | — | — | — | — | — | — | — | — |
| input_edge | 0 (NOT RUN) | — | — | — | — | — | — | — | — | — |
| multi_turn | 0 (NOT RUN) | — | — | — | — | — | — | — | — | — |

Paper-match denominators include only identifiable selected papers with a known target; the no-paper target is an offline oracle, not information provided to the app. Vague questions have no paper-match denominator. Category 11 contains 30 inputs across ten sessions, all still pending. Error observations: `full_read-06` and `vague-02` ended `forced_answer_invalid`; `vague-04` showed no matching paper; `vague-10` showed HTTP 503. A no-match rejection is not a crash.

### Central hypothesis: read versus no read

| Subset | Attempted read | N | Literal UA | Wrong UA among answerable-gold inputs | Mean F1 | Page error |
|---|---|---:|---:|---:|---:|---:|
| All gold | read | 9 | 33.3% | 33.3% | 0.051 | 11.1% |
| All gold | no_read | 61 | 24.6% | 17.6% | 0.173 | 0.0% |
| Correct selected paper | read | 7 | 42.9% | 42.9% | 0.039 | 14.3% |
| Correct selected paper | no_read | 53 | 24.5% | 16.3% | 0.198 | 0.0% |

Raw denominators: all-gold/read is 3 wrong UA / 9 answerable-gold inputs; all-gold/no-read is 9 / 51. Correct-paper/read is 3 / 7; correct-paper/no-read is 7 / 43. Genuine unanswerable-gold inputs are excluded from these wrong-UA denominators. Errors remain in the primary trajectory groups; answered-only sensitivity statistics are in `summary.json`.

**Classification: insufficient evidence.** The observed direction is opposite to the proposed never-read-is-worse hypothesis. It neither confirms that hypothesis nor establishes that read is harmful: read cases are scarce, difficulty is not randomized, some read arguments are malformed, several items repeat, and this is an incomplete run. Do not force read calls or modify rewards based on this split. No causal or statistical-significance claim is made.

### Classified observations

| Pattern | Classification | Evidence and implication |
|---|---|---|
| Missing or fuzzy target identity changes paper selection | Insufficient evidence for a code bug | Matched ten-item sets: exact title 10/10 intended papers; no title 1/10; shortened title 9/10. With no identifying information, the oracle target is often unknowable. Local `QasperCorpus.find_paper` reproduces all 79 completed browser routing outcomes (including the no-match result); the 503 has none. This is a demonstrated routing/UX limitation, not proof that the loop answers the wrong paper after being given the right one. |
| Incorrect/noncompliant answers after correct routing | Likely model-capability limit | `yes_no-03` and `yes_no-06` answer only `Sufficient`. None of the ten yes/no probes gives exactly `Yes` or `No`, although several prose answers convey a position. The unmodified scorer penalizes verbose answers. Source `parse_action` accepts arbitrary `<answer>` content; UI evidence alone cannot establish training as the cause. No model-chasing code change is proposed. |
| Malformed read arguments and repeated reads | Likely model-capability limit | Across 80 inputs: 23 attempted reads, 13 with invalid `p_N` shape. Examples: `para_id:p_1`, `[p_39]`, `para_id=p_41`. The current source `QasperCorpus.read` uses exact ID matching; the offline check records existence separately. `full_read-06` repeats valid `p_11` five times and ends `forced_answer_invalid`. UI does not expose tool returns or raw model text, so malformed arguments are not described as successful reads. |
| Long evidence does not ensure full reading | Insufficient evidence | Only 2/10 long-evidence probes attempt a read; the category has four independent source questions. A paragraph exceeding 150 words does not establish the answer lies past truncation or that read would fix it. |
| Literal versus semantic abstention differs | Likely model instruction/format limit, with metric limitation | 6/10 unanswerable-control variants output literal `Unanswerable`. `unanswerable-05` and `unanswerable-06` say the requested detail is not provided, which can be a reasonable semantic abstention despite zero literal-token F1. `unanswerable-07` discusses cognitive features when the question asks for linguistic features. Do not label every nonliteral response a confident hallucination. |
| Generic short questions select arbitrary plausible papers or reject | Insufficient evidence for a code bug | `Explain it.` returns a no-match message; `What dataset?` answers about IndoSum. No specific target was supplied. Future UX proposal, not applied: explicit paper selection/disambiguation in `frontend/src/App.tsx::App/submit`, carried through `backend/main.py::ChatRequest/chat` with validated IDs, rather than guessing user intent in the agent loop. This would need its own comparison before merging behavior. |
| Runtime service disappears | Insufficient evidence on root cause; environment interruption | HTTP 503 followed by a visible proxy 404. No backend logs available. Do not call this a model failure, backend crash, or confirmed runtime disconnect. Owner must restore a working endpoint before the remaining categories run. |
| XSS/Unicode/input boundary and cross-turn isolation | Insufficient evidence — NOT TESTED YET | Categories 9–11 are pending. Local source uses React text interpolation and sends only the current question, but that is not a browser-tested security or session result. |

**Confirmed genuine code/pipeline bugs: none established in the completed portion.** Candidate future locations are named above only where the evidence supports discussing a product-design proposal. No edit to `backend/agent_loop.py`, `backend/qasper_corpus.py`, `backend/reward.py`, or any prompt has been made.

### Resume and verification

1. Obtain a working Nova browser URL from the owner. Preserve results, update the claimed tab, and resume at `adversarial-01`; do not discard difficult or erroring probes.
2. Run the remaining 50 inputs, including all ten A→B→vague sessions without intervening reloads within each session. Verify HTML stays text and inspect citation modal behavior on representative turns.
3. Copy the append-only browser observations from the workspace checkpoint, then run `python -m scripts.simulate_user_questions summarize`. The Python script builds questions and summarizes browser observations; it makes no HTTP/API requests.
4. Recompute tables and classifications; audit recorder anomalies, gold/source identity, and error denominators. Complete a fresh review and verify only explicitly allowed new files are staged before committing/pushing to main.

Current diagnostic-tool verification: five focused unit tests passed. Full application tests were not run because no production code changed. See `PROTOCOL.md` for the execution decisions and evidence limitations.
