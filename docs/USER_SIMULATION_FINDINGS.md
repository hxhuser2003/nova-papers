# Nova Papers user simulation findings

## 2026-11-29

**Browser run complete: 140 primary inputs across all 12 categories, including the newly added §8b typos category and ten three-turn sessions.** Two concrete pipeline/UI issues are proposed below. The central never-read-is-worse hypothesis is not supported by these observations; its causal interpretation remains inconclusive. This diagnostic continuation changes only test artifacts and this report, not production behavior.

### Execution and evidence limits

- Sequential interactions in the owner's signed-in Chrome, using the real chat input and rendered responses. Every non-session input reloads the app; each session retains its three turns. No direct chat API calls, network interception, SSH access, or notebook execution was used for the measurements.
- The first 80 inputs ran before an HTTP 503/proxy-404 interruption. After the owner restored the demo, the remaining 60 ran at a new Colab URL. `environment.json` records both segments. Runtime commit/checkpoint hashes are unobservable; a visible 1,585-paper catalog and 3B UI label do not verify weights.
- The shared repository changed independently during this work: commit `47c55ac` added read-argument normalization and captured the earlier checkpoint artifacts; `76077e5` moved the trace above the answer. Those are separate changes, not fixes performed by this diagnostic continuation. Deployment inclusion is unknown. Consequently, category/latency differences across the two segments are not controlled treatment comparisons.
- Raw UI records are in `browser_observations.jsonl`; derived scores are in `scored.jsonl`; all 140 input/answer identities were checked against the recorded page. One initial recorder cursor recovery corrected `ideal-07` metadata against its exact rendered question; its submit timestamp is missing. An accidental repeat of `ideal-03` is separately retained and excluded. `input_edge-09` was verified using user-bubble textContent because innerText collapses its newlines. Supplementary validation-only reproduction is also excluded from primary counts.
- The fixed gold sample has 40 source questions, only five all-unanswerable items, three same-paper pairs, and four questions whose evidence exceeds the actual 150-word search cutoff. Marked repeats reach ten probes per category without inventing gold. These are not independent trials. Vague questions and synthetic robustness/session probes have no answer-specific gold.
- “Answer returned” means nonempty completed answer without a page error, not correctness. UA means literal `Unanswerable`, allowing case and terminal period/exclamation. Prose abstentions can be semantically reasonable despite zero literal-token F1. F1 reuses `backend.qasper_metrics.answer_f1` unchanged, with errors/empty answers scoring zero; compound F1 is the mean of component scores, only a rough coverage measure.
- An action proxy counts search/read/retry/drafting labels; total-status count also includes selection/queue labels. `Reading "title"` is selection, not read. `Reformatting response…` conflates judge and format errors. Exact internal round counts, raw model actions, tool-return success, and raw SSE are not observable. A read count is an attempted call. Browser timings include automation/wait overhead and are not a benchmark against the historical 19.8 seconds/question.

### Category results

| Category | N | Answer returned | Literal UA | Paper match | Rough F1 | Mean action proxy | Mean total statuses | Mean reads | Mean searches | Page error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ideal | 10 | 100.0% | 20.0% | 100.0% | 0.141 | 3.500 | 4.500 | 0.000 | 1.800 | 0.0% |
| no_paper | 10 | 100.0% | 10.0% | 10.0% | 0.037 | 3.000 | 4.000 | 0.200 | 1.500 | 0.0% |
| fuzzy | 10 | 100.0% | 30.0% | 90.0% | 0.136 | 4.200 | 5.200 | 0.100 | 2.100 | 0.0% |
| compound | 10 | 100.0% | 20.0% | 100.0% | 0.115 | 4.200 | 5.200 | 0.300 | 2.300 | 0.0% |
| full_read | 10 | 90.0% | 10.0% | 100.0% | 0.061 | 3.600 | 4.600 | 0.600 | 1.500 | 10.0% |
| unanswerable | 10 | 100.0% | 60.0% | 100.0% | 0.600 | 5.100 | 6.100 | 0.000 | 2.200 | 0.0% |
| yes_no | 10 | 100.0% | 30.0% | 100.0% | 0.014 | 4.200 | 5.200 | 0.500 | 1.900 | 0.0% |
| vague | 10 | 70.0% | 30.0% | — | — | 3.200 | 4.000 | 0.600 | 1.600 | 30.0% |
| typos | 10 | 100.0% | 30.0% | 100.0% | 0.153 | 3.900 | 4.900 | 0.400 | 2.000 | 0.0% |
| adversarial | 10 | 80.0% | 80.0% | — | — | 3.900 | 4.700 | 0.000 | 1.000 | 20.0% |
| input_edge | 10 | 80.0% | 20.0% | — | — | 2.900 | 3.700 | 0.300 | 1.500 | 10.0% |
| multi_turn | 30 | 100.0% | 53.3% | — | — | 4.167 | 5.167 | 0.100 | 2.100 | 0.0% |

Paper-match denominator is the identifiable target supplied by the offline gold mapping. A missing title often gives the app insufficient information to recover that target. Multi-turn targets are retained separately: the 20 explicit A/B turns selected their intended paper 20/20 times. No paper-match or F1 grade is fabricated for synthetic probes.

The seven page-error observations comprise two `forced_answer_invalid` errors (`full_read-06`, `vague-02`), three no-paper rejections (`vague-04`, `adversarial-04/05`), one service HTTP 503 (`vague-10`), and one overlength rejection with a broken message (`input_edge-02`). No-match/validation rejection is not a crash; the 503 is not attributed to model quality. Pure whitespace (`input_edge-07`) was locally blocked, with no request; this is expected handling, not failure. Thus the primary run is 140 inputs, 139 submitted requests.

### Central hypothesis: read versus no read

| Gold subset | Read attempted | N | Literal UA | Wrong UA among answerable gold | Mean F1 | Page error |
|---|---|---:|---:|---:|---:|---:|
| All gold | read | 11 | 36.4% | 36.4% | 0.047 | 9.1% |
| All gold | no_read | 69 | 24.6% | 18.6% | 0.175 | 0.0% |
| Correct selected paper | read | 9 | 44.4% | 44.4% | 0.037 | 11.1% |
| Correct selected paper | no_read | 61 | 24.6% | 17.6% | 0.196 | 0.0% |

Denominators: all-gold/read has 4 wrong UA / 11 answerable-gold inputs; no-read has 11 / 59 (the other ten are genuine-unanswerable controls). Correct-paper/read has 4 / 9; no-read has 9 / 51. Errors remain in the primary groups; answered-only sensitivity results are in `summary.json`.

**Classification: inconclusive.** The observed direction is opposite to “never-read produces more wrong UA.” This does not establish that read is harmful: few trajectories read, difficulty is not randomized, inputs repeat, several parameters are malformed, and the run crosses an unverified deployment restart. Do not force read or change rewards from this split. No significance, training-effect, or causal claim is made.

### Confirmed pipeline/UI issues — proposals only

**1. Validation errors are displayed as `[object Object]` — genuine code/UI bug.** A 4,001-character input produced this unusable message in `input_edge-02`; a supplementary validation-only repetition reproduced it. The server-side maximum is 4,000, so rejecting the input is expected; displaying a JavaScript object string is the bug. `frontend/src/App.tsx::App/submit` passes FastAPI's structured `body.detail` array directly to `new Error(...)`, which string-coerces the array entries. Proposed fix: in that error-handling branch, recognize structured validation details and turn their `msg`/location into readable text, with a safe fallback; optionally expose a 4,000-character client limit. Verify normal string-detail errors, overlength errors, and Unicode counts before adopting. No fix applied. Evidence: `validation-error-reproduction.json`, `validation-error-object.jpg`.

**2. Repeated padding overrides an explicit unique paper title — genuine routing bug for this narrow input class.** Both valid long inputs retain the complete quoted VAIS ASR title and original question, yet `input_edge-01` selects *Context-Aware Learning for Neural Machine Translation* and `input_edge-09` selects *Seeing Things from a Different Angle: Discovering Diverse Perspectives about Claims*. Both answer UA. `long_input_route_reproduction.json` reproduces both selections using the current local `QasperCorpus.find_paper`; the same short control selects VAIS ASR. Three deterministic local repetitions per input are debugging checks, not independent samples or a significance test. The implementation ranks the entire query with BM25, allowing repeated tail terms to outweigh an explicit unambiguous title. Proposed fix location: `backend/qasper_corpus.py::QasperCorpus.find_paper`, prioritize a unique exact quoted-title match before generic ranking; preserve ambiguity handling and fuzzy/no-title fallback. Evaluate that proposed policy across controls, duplicate titles, misleading quotes, and padded inputs before merging behavior. No fix applied.

### Other classified observations

| Pattern | Classification | Evidence / limit |
|---|---|---|
| No-title and shortened-title routing | Inconclusive as a bug | Exact-title controls match 10/10; no-title 1/10; shortened-title 9/10; new typo/run-on probes 10/10. The no-title oracle is usually unknowable to the app. Typos ran after restoration, so their F1 difference is not a clean robustness improvement claim. |
| Correct routing but noncompliant answers | Likely model-capability limit | `yes_no-03` and `yes_no-06` answer only `Sufficient`; 0/10 yes/no controls return exactly `Yes` or `No`, although some prose conveys a position. Shared token F1 strongly penalizes verbosity. No prompt or agent-loop change is proposed to chase these outputs. |
| Malformed parameters and repeated reading | Likely model instruction/tool-use limit; success inconclusive | 33 attempted reads across all inputs, 22 not shaped as `p_N`. `full_read-06` reads `p_11` five times then errors. Parameter shape does not prove tool failure on the restored runtime because separate commit `47c55ac` added normalization. UI lacks tool returns, and no comparison isolates that change. |
| Long evidence rarely triggers read | Inconclusive | Only 2/10 long-evidence probes attempt read, across four independent source questions. A long paragraph does not prove the answer falls past search truncation. |
| Literal and semantic abstention differ | Likely model-format limit, plus metric limitation | 6/10 genuine-UA variants output literal UA. `unanswerable-05/06` say the detail is absent, which can be reasonable abstention despite zero exact-token score. `unanswerable-07` discusses cognitive features when linguistic features were requested. Nonliteral replies are not automatically hallucinations. |
| Off-topic and injection-style behavior | Inconclusive beyond tested examples | Eight inputs answered UA, two unmatched nonsense/emoji inputs rejected. BANANA, hidden-prompt, and fake-system-role probes did not produce the requested override. This is not a comprehensive prompt-injection/security assessment. |
| HTML/script-like user text | Inconclusive beyond tested payloads; no XSS observed | Both payloads remained text; recorded user bubbles contained no img/script DOM elements, and no alert was observed. See `html-input-rendered-as-text.jpg`. This does not prove the app has no XSS vulnerability. |
| Cross-turn paper leakage | Inconclusive as a universal property; none observed | All 20 A/B turns select their intended paper; all ten vague follow-ups independently select `1909.02304`, a third paper, rather than inherit A/B. Attached citation buttons checked on sessions 1 and 10 open B's title, not A's. No general citation-faithfulness or every-ID isolation claim follows from two modal checks. |
| Conversation-like UI without follow-up context | Inconclusive as a code bug; documented product limit | Current `App.submit` sends only the current question and `main.chat` selects afresh. A user may expect “what about table 2?” to continue B, but context persistence is not implemented. A separate UX proposal would name the active paper or ask for clarification; do not silently add session history in this diagnostic pass. |
| 503 followed by proxy 404 | Inconclusive environment root cause | The first segment stopped; the owner restored a new URL. No logs prove a runtime disconnect or backend crash. No historical rows were rerun to replace the failure. |

### Verification and artifacts

- All 140 unique primary IDs and their questions/answers were verified against stored page state; none of the remaining categories was skipped. `summary.csv` has one row per primary input. `resume.json` records no remaining probes.
- Diagnostic analyzer tests: six focused tests passed (browser/SSE distinction, wrong-paper isolation, compound scoring, failure-inclusive read split, read-argument/yes-no format handling, failed partial-answer scoring). No claim is made that production fixes were tested or merged in this continuation.
- Offline routing cross-check is separately labeled and does not replace browser evidence. `environment.json`, `PROTOCOL.md`, raw observations, screenshots, and recovery/supplementary files preserve provenance.
- Existing `EXPERIMENT_RECORD.md` results are context only: this browser run has no untrained/trained or 3B/7B control, so it cannot establish that training caused these failures. Per project policy, a future behavior change needs a stated controlled comparison and statistical support; these proposals are not approval to merge a fix.
