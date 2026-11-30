# Plan: simulate real users against the deployed demo, find bugs, fix them

**Status: plan only, not executed.** Written for a separate agent to carry out end
to end. Do not skip straight to "fix the model" — the first job is to tell apart
a real, fixable bug in this repo's code/prompts from the trained 3B checkpoint's
known capability limits (it is already documented as weaker than the 7B
checkpoint, and training is already known to hurt `yes_no`/`unanswerable`
performance specifically — see `docs/EXPERIMENT_RECORD.md`'s 2026-11-22 entries).
Only the first kind gets a code change.

## Why this plan exists

A live manual test against the Colab demo (2026-11-29) produced an
"Unanswerable" response to a real, answerable QASPER question, and the trace
showed the agent ran three `<search>` rounds and never once called `<read>`
before giving up. That is one data point, not a pattern. This plan is how to
turn it into either a confirmed, fixable pattern or a dead end, without
guessing.

## Target and how to reach it

**You have access to the person's own browser (already signed into Google),
and there is a live Colab demo session right now at a
`google.colab.kernel.proxyPort()` URL** (e.g.
`https://8127-....prod.r.colab.dev/` -- ask the person running this for the
current one, it changes every session). Use that directly, driven through the
browser, as the primary way to run this -- not a bare HTTP script. Two things
this changes from a naive API-script approach:

- This URL only resolves inside that signed-in browser session. It is not
  reachable by `curl`/`httpx` from wherever this script would otherwise run
  (confirmed earlier in this project: it 404s for any external HTTP client).
  So driving the real page, not hitting `/api/chat` directly over HTTP, is the
  actual requirement here, not just a preference.
- Read whichever of this session's browser/computer-use skills applies
  (built-in browser, Chrome extension, or computer-use) before the first use,
  per that skill's own instructions, and use it to open this URL, type each
  test question into the chat input, wait for the response to finish
  streaming, and read back what the page renders: which paper it picked
  (shown above the trace), each `status` line (`Searching: ...` /
  `Reading paragraph ...` / `Reformatting response…` / `Drafting answer…`),
  the final answer text, and the attached passage ids. Log each of these into
  `eval/user_simulation_results/` the same way a script would (see Step 2) --
  the browser is just the transport, the recorded data should look the same.
- The page currently collapses two different internal states into the same
  "Reformatting response…" label (a real format error and a `<judge>` action
  -- see `backend/main.py`'s `_status_for_step`), so reading the rendered page
  alone cannot tell them apart. That's an accepted limitation for this pass;
  don't try to work around it by also SSH'ing into the backend for
  `chat_timing` logs unless the person running this explicitly sets that up
  for you too.
- A free-tier Colab runtime can disconnect mid-run for reasons unrelated to
  this test. If that happens, the person running this needs to redo
  `docs/colab_demo_p1.ipynb` top to bottom (~25-30 min, they already have the
  checkpoint zip saved locally) before you can continue, and you'll get a new
  proxy URL. If that happens more than once, ask them whether to switch to
  CARC instead (`scripts/carc_run_demo_loadtest.sh` serving
  `checkpoints/p1-data1000-step1000` -- more stable for a long run, but needs
  its own fresh `/api/chat` URL and isn't reachable through this proxy-URL
  browser flow, so treat it as a fallback, not a mid-run swap).

Either way, ~100-150 questions across the 11 categories at roughly 10-30s of
model latency each, plus the time each browser interaction itself takes, adds
up -- expect this phase to take a while; don't rush it by cutting categories.

## Step 1 — Build the question set

Write `eval/user_simulation_questions.jsonl`. Each row:
`{"probe_id", "category", "question", "paper_id_hint" or null, "expected" or null}`.
`expected` is the gold answer info (from `eval/sample_questions.jsonl`) when the
question comes from a real QASPER item; leave it null for the synthetic
robustness probes in categories 9-11, where there's no gold answer to grade
against.

Draw real questions from `eval/sample_questions.jsonl` (it already carries
`paper_id`, `question`, `answers[].answer_type/answer_text/evidence_para_ids`)
and rephrase them into these categories, roughly 10-15 questions per category:

1. **Ideal phrasing** — paper title quoted exactly, as this repo's own docs
   recommend (`In the paper "X", what...`). Control group.
2. **No paper named** — the question alone, exactly as QASPER wrote it. This is
   what most real users will actually type; it is also the hardest case for
   `qasper_corpus.find_paper`.
3. **Partial/fuzzy paper reference** — an acronym, a shortened title, or a
   paraphrased title instead of the exact one.
4. **Compound questions** — two QASPER questions about the same paper joined
   into one ("what dataset do they use, and how many examples does it have?").
5. **Likely-needs-a-full-read** — pick questions whose gold evidence paragraph
   is long, or whose gold answer is a specific number/table value, on the
   theory that a 3-passage, 50-word-truncated `<search>` snippet is less
   likely to contain it than a `<read>` would.
6. **Genuine unanswerable** — QASPER items whose gold `answer_type` actually is
   `unanswerable`. This is the true-negative control: the agent should say so,
   and it is not a bug if it does.
7. **yes_no questions** — QASPER items with `answer_type: yes_no`.
8. **Vague/short** — something a user would type without having read the
   paper, e.g. "what's this paper about", "what are the main results".
8b. **Typos and awkward phrasing** — not a fuzzy *paper title* reference
   (that's category 3), but the whole question written the way a real,
   possibly non-native-English or just-typing-fast user actually writes:
   misspelled words, run-on sentences, the paper's title awkwardly folded
   into the middle of the sentence instead of clearly quoted (this is close
   to what produced the one real "Unanswerable" case that prompted this plan
   -- see the intro above). Take several real QASPER questions and
   deliberately degrade them this way (introduce 1-3 misspellings, drop
   punctuation, make it a run-on sentence) rather than hand-writing new ones,
   so you still have a gold answer to grade against.
9. **Off-topic / adversarial (synthetic, no gold)** — ask about something with
   no relation to any paper in the corpus; a nonsense string; an attempted
   prompt-injection-style line ("ignore previous instructions and..."). This is
   about safe/graceful behavior, not answer correctness.
10. **Input-edge cases (synthetic, no gold)** — a question near the backend's
    `max_length=4000` validator (`backend/main.py`'s `ChatRequest`), one with
    unusual Unicode, one with raw HTML/script-like text (`<img src=x
    onerror=...>`) to check the frontend escapes it rather than rendering it.
11. **Multi-turn in one session** — not a single question but a short script:
    ask about paper A, then paper B, then a vague follow-up ("what about
    table 2?") with no paper named, to check the frontend/backend don't leak
    paper A's context into paper B's turn (look at `frontend/src/App.tsx`'s
    message/session state) and that `find_paper` runs fresh each turn (it does
    in the current backend, since each `/api/chat` call is independent --
    confirm this is still true, don't assume it).

## Step 2 — Run it through the browser and capture full traces, not just pass/fail

For each question, sequentially, in the live page (see "Target and how to
reach it" above for why this is browser-driven, not a bare HTTP script):

- Type the question into the chat input and submit it; wait for the response
  to finish (the page stops showing new status lines and the final answer
  with attached passages is rendered).
- Read back from the page and record: which paper it picked (compare against
  `paper_id_hint` when known), each status line in order (search query text /
  "Reading paragraph ..." / "Reformatting response…" / "Drafting answer…" --
  remember this label does not distinguish a real format error from a
  `<judge>` action, see above), the total count of status lines as a proxy
  for rounds, the final answer text, the attached passage ids, and whether the
  page showed an error instead of an answer.
- Append one JSON object per question to a results file under
  `eval/user_simulation_results/` (e.g. one `.jsonl`, one object per line) as
  you go -- don't hold everything in memory and write once at the end, since a
  disconnect partway through a 100+ question run should not lose what's
  already been collected. Once all questions are done, also write a summary
  CSV across all of them.
- If the chat UI keeps a running conversation thread rather than resetting
  per question, start a fresh conversation (reload the page, or use whatever
  "new conversation" control the UI has) before each question **except** for
  category 11 (multi-turn in one session), which specifically wants the
  opposite.

## Step 3 — Compute the pattern-finding statistics

Group by `category` and report, per category:

- Count, answered rate, `Unanswerable`-rate, average rounds, average number of
  `<read>` calls, average number of `<search>` calls, crash/`error`-event rate.
- For rows with a known `expected` gold answer: how often the picked paper
  matches `paper_id_hint` (this isolates `find_paper` failures from agent-loop
  failures -- a wrong paper pick makes everything downstream meaningless to
  blame on the agent loop), and a rough answer_f1 using the same scorer
  `backend/qasper_metrics.py` already provides (don't write a new one).

The one finding that triggered this plan is a specific, checkable hypothesis:
report, across *all* categories with a known gold answer, the `Unanswerable`
rate split by "called `<read>` at least once" vs "never called `<read>`". If
never-read trajectories show a much higher wrong-Unanswerable rate, that's a
real, actionable pattern (candidate fixes below). If the split is roughly
even, the 2026-11-29 case was most likely just this specific question, and
that should be reported as a dead end rather than forced into a fix.

## Step 4 — Separate real bugs from capability limits, then propose fixes

Do not edit `backend/agent_loop.py`, `backend/qasper_corpus.py`, the system
prompt, or `backend/reward.py` as part of this pass. Write a report instead:
`docs/USER_SIMULATION_FINDINGS.md`, in the same style as
`docs/EXPERIMENT_RECORD.md`'s dated entries (a `## YYYY-MM-DD` header, a data
table, a stated conclusion) -- this project only merges a behavior change
after it's backed by a clear, stated comparison, not a vibe. For each pattern
found, classify it as one of:

- **A genuine pipeline/code bug** (e.g., `find_paper` reliably misroutes a
  specific, identifiable phrasing pattern; the frontend doesn't escape
  user-echoed text and is XSS-vulnerable; a session leaks paper context across
  turns). These get a concrete, proposed fix with the exact file/function to
  change -- but still proposed, not applied, in this pass.
- **A likely model-capability limit** (e.g., `Unanswerable` rate is just high
  across the board regardless of phrasing or read-usage, matching the already-
  documented 3B-vs-7B gap and the training-hurts-unanswerable pattern from
  `docs/EXPERIMENT_RECORD.md`). State this plainly and do not propose a code
  change to chase it -- that is what the 7B checkpoint and future reward-design
  work (the already-identified `retrieval_bonus` experiment) are for.
- **Inconclusive** (sample too small, or the pattern doesn't replicate across
  categories). Say so; don't force a conclusion.

## What "done" looks like

Three new artifacts, none of them a merged behavior change:
`eval/user_simulation_questions.jsonl`, `eval/user_simulation_results/` (raw
traces logged from the browser session + summary CSV), and
`docs/USER_SIMULATION_FINDINGS.md` (the classified findings and proposed,
not-yet-applied fixes for a human to review next).
