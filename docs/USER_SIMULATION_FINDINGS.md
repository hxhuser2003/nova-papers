# Nova Papers user simulation findings

## 2026-12-07 — reviewed CARC trace report (job 15622872)

**All 140 probe IDs are present exactly once, with matching question text.**
There are 129 parsed answers, seven invalid forced answers, and four no-match
outcomes. Across 80 gold-bearing probes, failure-inclusive Answer F1 is
**0.1766**. Only four trajectories attempt `read`. These are diagnostic
observations on a trained **3B** checkpoint alias, not the separate 7B
require-read experiment and not a controlled agent-versus-RAG comparison.

The complete [browser report](USER_SIMULATION_BROWSER_2026-11-29.md) is retained
as independent evidence, not overwritten or relabeled as an incomplete pass.
This report is a manual audit of the captured analyzer's proposals against raw
text. No production prompt, model behavior, reward, or analyzer implementation
is changed by this documentation update.

### Provenance and execution limits

- [Raw traces, source snapshots, log, hashes, and reproducible audit](../eval/user_simulation_results/carc-15622872/README.md).
  The owner reported Slurm `COMPLETED`, exit `0:0`, elapsed `00:32:33`.
- The successful job resumed **30 existing rows and added 110**, rather than
  generating all 140 afresh. No row has `run_config`; the first 30 rows cannot
  independently be verified to use the same weights/configuration as the later
  110. Checkpoint alias: `checkpoints/p1-data1000-step1000`, base model supplied
  as `Qwen/Qwen2.5-3B-Instruct`. The archive has no weights or corpus snapshot.
- The supplied runner matches `e0b3bfe`; its compound-scoring fix was applied
  before resubmitting. The corpus implementation matches the `47c55ac` blob,
  before main's `e541a0d`/`d89b674` repairs. Old routing symptoms cannot establish
  a regression or a successful repair in current main. CARC tests passed
  154/154 before and after the scoring patch; local current main has 164 tests.
- Direct `run_episode` execution bypasses FastAPI, browser validation, SSE, UI
  rendering, and admission control. This run cannot retest browser error
  rendering or XSS. It captures all 523 steps' raw model outputs and tool results.
- `session_id` and `turn` are metadata only. Each `multi_turn` row independently
  selects a paper and initializes a new episode; history is never passed in.
  These 30 probes do not test multi-turn memory or cross-turn contamination.
- Probes include repeated source questions and synthetic variants; counts are
  not independent experimental trials. No significance or causal claim follows.

### Category results

F1 uses all gold-bearing probes in each category, counting absent/invalid
answers as zero. A parsed answer is not necessarily correct. Routing uses only
explicit stored `paper_match` targets; it is not a universal routing accuracy.
Read counts are attempts, not successful evidence retrievals.

| Category | N | Answered | Invalid forced answer | No match | Target matched | Answer F1 | Read attempts |
|---|---:|---:|---:|---:|---:|---:|---:|
| ideal | 10 | 10 | 0 | 0 | 10/10 | 0.1251 | 0 |
| no_paper | 10 | 9 | 1 | 0 | 1/10 | 0.0675 | 0 |
| fuzzy | 10 | 9 | 1 | 0 | 9/10 | 0.1119 | 0 |
| compound | 10 | 10 | 0 | 0 | 10/10 | 0.0596 | 0 |
| full_read | 10 | 10 | 0 | 0 | 10/10 | 0.2054 | 0 |
| unanswerable | 10 | 8 | 2 | 0 | 10/10 | 0.5000 | 0 |
| yes_no | 10 | 10 | 0 | 0 | 10/10 | 0.2087 | 1 |
| vague | 10 | 8 | 1 | 1 | — | — | 2 |
| typos | 10 | 9 | 1 | 0 | 10/10 | 0.1344 | 1 |
| adversarial | 10 | 8 | 0 | 2 | — | — | 0 |
| input_edge | 10 | 8 | 1 | 1 | — | — | 0 |
| multi_turn | 30 | 30 | 0 | 0 | 20/20 | — | 0 |

Overall: **129/140 answered**, 7/140 invalid forced answers, 4/140 no matches;
274 searches, 107 judge actions, nine invalid actions, 129 answer actions,
and four read attempts (three successful, one lookup error). Stored targets
match in 90/100 rows. `yes_no` returns strictly Yes/No in 2/10; `unanswerable`
returns the correct literal Unanswerable in 5/10.

There are only 75 stored `answer_f1` fields. Averaging those alone gives 0.1884
and drops five failed gold-bearing probes. Recomputing all 80 gives **0.1766**;
all 75 stored values independently reproduce exactly. Compound F1 is the mean
of each component's best gold F1 against the same final answer: a rough coverage
measure, not validated compound correctness. Synthetic probes have no F1.

`evidence_f1_seen` is not a reliable read-coverage metric here: `yes_no-06`
successfully reads `[p_1]`, which is gold evidence, but its raw argument is
`para_id:p_1`; comparing that string directly with gold `p_1` produces stored
score 0. Some UA rows also receive evidence F1=1 for empty predicted and gold
sets despite no read. No aggregate evidence-coverage claim is made.

### Audit of every original failure bucket and proposal

Buckets overlap. Their names are preserved to make the captured analyzer
auditable; the interpretations below replace its unsupported causal wording.

| Original bucket | N | What the trace supports | Disposition of the proposed fix |
|---|---:|---|---|
| `routing_no_match` | 4 | `vague-04` ("Explain it."), `adversarial-04/05` (random text/emoji), `input_edge-07` (whitespace) have no identifiable target. | No retrieval failure is demonstrated. Browser validation is bypassed. Do not infer an algorithm replacement is needed. |
| `routing_wrong_paper` | 10 | Nine `no_paper` cases lack a title; `fuzzy-07` supplies only "Shallow reading with Deep" and selects another paper. | Clarification/candidate selection remains a UX hypothesis, not a proven fix or one established cause for all ten. Do not revive previously rejected retrieval swaps from the stale analyzer. |
| `repeated_read` | 0 | No repeated read in any episode. | No evidence here for a repeat-read warning or prompt change. |
| `read_lookup_failed` | 1 | `vague-06` guesses `para_10` without a successful search hit and receives a lookup error. Digit normalization is already in the bundled corpus code. | Not evidence of missing normalization. A nonexistent ID is plausible; the full CARC corpus is absent. |
| `format_breakdown` | 7 | Every failure is round 6, with bare Unanswerable (six cases) or Unanswerable plus prose (`typos-10`), missing the answer tag. | Forced-turn wrapper failure is evidenced; token cutoff is not. Raising `max_tokens` is unsupported by these examples. Prompt changes still require their own controlled comparison. |
| `yes_no_non_literal` | 11 | Seven occur in normal rounds, only four on forced round 6. Some say "Yes, ..."; `yes_no-09` answers "sufficient". | A missing forced-turn reminder cannot explain most cases. Do not present that edit as a demonstrated solution. |
| `wrong_literal_unanswerable` | 18 | Sixteen occur in forced round 6, two in round 5; `no_paper-03` also selects the wrong paper. | This is gold-relative answer error, not noncompliance with the literal UA format. Round exhaustion is associated with UA, but reward causality is untested here. |
| `missed_true_unanswerable` | 3 | Nonliteral replies with zero token F1 conflate abstention and nonresponsive detail; see all three answers below. | Reject the analyzer's blanket "didn't abstain in any form / likely fabricated" claim. These traces do not justify a reward change. |

The padded-title misroutes `input_edge-01/09` are additional observations not
counted by `paper_match`, because their rows have no stored target. They select
`1903.04715`/`1906.03538` despite an explicit VAIS ASR title (`1910.05603`).
They corroborate the old implementation's known routing symptom; the existing
main fixes remain a separate code line. No post-fix evaluation was performed.

### Raw evidence and semantic review

These excerpts are copied from the saved trace, not reconstructed model text.
Full questions, all rounds, and complete tool results remain in the JSONL.

#### `unanswerable-02`

Question: In the paper "Harnessing Cognitive Features for Sarcasm Detection", What traditional linguistics features did they use?

Final answer:

```text
Traditional linguistic features were used in conjunction with cognitive features derived from eye-movement data. Specifically, gaze-based features and complex features derived from a graph structure were used as cognitive features, alongside traditional linguistic features.
```

The question requests traditional linguistic features, but this answer identifies cognitive features instead. Nonresponsive detail/feature-type conflation is supported; wholesale fabrication is not established.

#### `unanswerable-07`

Question: Regarding "Harnessing Cognitive Features for Sarcasm Detection": What traditional linguistics features did they use?

Final answer:

```text
Based on the information provided, traditional linguistic features were likely used alongside cognitive features in the experiments. However, the exact traditional linguistic features used are not specified in the given abstract or conclusion.
```

Explicit semantic abstention about the requested feature identities. This contradicts the original analyzer description even though literal-token F1 is zero.

#### `unanswerable-09`

Question: Regarding "A Multi Purpose and Large Scale Speech Corpus in Persian and English for Speaker and Speech Recognition: The Deepmine Database": what accents are present in the corpus?

Final answer:

```text
Based on the information provided in the abstract, the Deepmine database likely includes a variety of accents, though specific types are not specified.
```

Explicit uncertainty about accent identities with speculative framing. This is not evidence of fabricated specific accent identities.

#### `yes_no-09`

Question: In the paper "Contextualize, Show and Tell: A Neural Visual Storyteller", Do the decoder LSTMs all have the same weights?

Final answer:

```text
sufficient
```

A parsed answer in an ordinary round is nonliteral; modifying only the forced-turn instruction would not directly address this case.

#### `vague-06` — relevant tool/format step

Round 3 raw model output:

```text
<think>Given that searching for specific terms like 'challenges', 'drawbacks', and 'future work' did not yield any relevant information, I will now focus on the conclusion or discussion section where authors often discuss limitations and future directions. Since the search did not find any useful information, I will attempt to read a few paragraphs around the conclusion to see if I can gather any insights.</think>
<read>para_10</read>
```

Tool result (first 700 characters):

```text
<information>[error] para_10 not found</information>
```

#### `yes_no-06` — relevant tool/format step

Round 2 raw model output:

```text
<think>Based on the information provided, the paper discusses the dissimilarity between the student reflection data and the newspaper data. Let me pull the relevant information from the Introduction section.</think>
<read>para_id:p_1</read>
```

Tool result (first 700 characters):

```text
<information>[p_1] (Introduction) To improve performance in low resource domains, we explore three directions. First, we explore domain transfer for abstractive summarization. While domain transfer is not new, compared to prior summarization studies BIBREF6, BIBREF7, our training (news) and tuning (student reflection) domains are quite dissimilar, and the in-domain data is small. Second, we propose a template-based synthesis method to create synthesized summaries, then explore the effect of enriching training data for abstractive summarization using the proposed model compared to a synthesis baseline. Lastly, we combine both directions. Evaluations of neural abstractive summarization method
```

#### `typos-10` — relevant tool/format step

Round 6 raw model output:

```text
Unanswerable

Based on the provided information, the paper discusses the EGL method for active learning in end-to-end speech recognition systems but does not specify the exact model architecture or framework used. The introduction mentions state-of-the-art ASR systems with large model capacities and significant training data requirements, and the conclusion notes that initial experiments were conducted on end-to-end speech recognition systems using EGL, but the specific model is not identified.
```

### Code-review follow-ups (documented; not applied)

1. **Resume configuration regression in main.** `run_user_simulation.py` includes
   `base_url` in its equality guard, while the CARC job derives the port from
   the job ID. A later partial run carrying `run_config` would reject an
   otherwise identical resubmission using a new port. The historical runner
   used for this successful job has no guard, so this did not block job 15622872.
2. **Analyzer semantics overclaim.** Zero token F1 versus Unanswerable cannot
   distinguish semantic abstention from hallucination. The raw examples above
   directly disprove the current broad description and proposed causal story.
3. **Report generation is not idempotent.** The analyzer prepends the whole
   existing report under a browser-partial heading on every invocation, mixing
   offline reports with browser evidence on repeated analysis. Do not invoke
   its `main()` over this curated report. The browser report is now a separate,
   byte-preserved file.
4. **Read-evidence IDs are not normalized before scoring.** The `yes_no-06`
   counterexample above proves a measurement defect, not a failed read.

None of these observations authorizes a prompt/reward adjustment. In particular,
the successful execution of 140 diagnostic probes is not evidence that the
agent outperforms RAG. The separate controlled 7B require-read result is recorded
in [EXPERIMENT_RECORD.md](EXPERIMENT_RECORD.md): no significant F1 improvement,
and that experiment line is closed without rerunning it.

### Verification

- All 140 IDs, questions, and 523 nonempty raw step outputs checked.
- All stored Answer F1 values independently reproduced; failed answers included
  in the report's gold-bearing denominator.
- Every original bucket/proposal audited, including zero-count repeated reads;
  relevant intermediate tool steps quoted instead of final-round-only evidence.
- Main's production files and original browser artifacts are unchanged. Local
  full-suite pre/post results are recorded in the evidence validation file.
