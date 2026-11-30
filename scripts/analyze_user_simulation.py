"""Reads eval/results/user_simulation_full.jsonl (written by
scripts/run_user_simulation.py) and writes docs/USER_SIMULATION_FINDINGS.md:
every failure bucketed into a specific, evidence-backed cause -- quoting the
actual raw model text behind it -- never a blanket "model capability" label.
Each bucket that reaches a minimum count gets one concrete, proposed (not
applied) fix, naming the exact file/instruction to change.

No GPU needed; this is pure analysis over the already-collected JSONL.

Usage: python -m scripts.analyze_user_simulation
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

IN_PATH = ROOT / "eval" / "results" / "user_simulation_full.jsonl"
OUT_PATH = ROOT / "docs" / "USER_SIMULATION_FINDINGS.md"


def load_rows() -> list[dict]:
    return [json.loads(l) for l in open(IN_PATH, encoding="utf-8") if l.strip()]


def classify(rows: list[dict]) -> dict[str, list[dict]]:
    buckets: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("no_match"):
            buckets["routing_no_match"].append(r)
            continue
        if r.get("paper_match") is False:
            buckets["routing_wrong_paper"].append(r)

        steps = r.get("steps", [])
        read_contents = [s["action_content"] for s in steps if s["action_kind"] == "read"]
        if len(read_contents) != len(set(read_contents)) and read_contents:
            buckets["repeated_read"].append(r)

        failed_reads = [
            s for s in steps
            if s["action_kind"] == "read" and s["tool_result"] and "[error]" in s["tool_result"]
        ]
        if failed_reads:
            buckets["read_lookup_failed"].append(r)

        if r.get("terminated_reason") in ("repeated_format_error", "forced_answer_invalid"):
            buckets["format_breakdown"].append(r)

        if r.get("yes_no_format_ok") is False:
            buckets["yes_no_non_literal"].append(r)

        if r.get("wrong_unanswerable"):
            buckets["wrong_literal_unanswerable"].append(r)

        if r.get("gold_is_unanswerable") and not r.get("literal_unanswerable") and (r.get("answer_f1") or 0) == 0:
            buckets["missed_true_unanswerable"].append(r)
    return buckets


PROPOSALS = {
    "routing_no_match": (
        "Already quantified offline, deterministically, independent of this run "
        "(n=500 bare QASPER questions against the live corpus, seed=2026): top-1 "
        "find_paper hit rate is ~31-33% depending on tokenizer details. Two "
        "tested, rejected fixes, don't propose either again: (a) ranking with "
        "full paper text instead of title+abstract makes it *worse* (26.2%, 48 "
        "regressions vs 16 recoveries); (b) replacing BM25 with all-MiniLM-L6-v2 "
        "embedding similarity is *much worse* (12.6% vs 31.2% BM25 on the same "
        "500-question sample, 99 regressions vs only 6 recoveries) -- a generic "
        "sentence embedding model has no grounding in this corpus's domain-specific "
        "vocabulary (dataset/model/method names), which is exactly what QASPER "
        "questions echo verbatim from the source paper and what BM25's keyword "
        "matching is built to catch; this is the second retrieval site in this "
        "project (after in-paper search()) where embeddings underperform plain "
        "BM25, not an isolated fluke. Stop testing retrieval-algorithm swaps for "
        "this step. The remaining, not-yet-tested candidate is a UX change, not an "
        "algorithm change: surface the top-k candidates to the user instead of "
        "silently committing to the top-1 guess (frontend/backend change in "
        "frontend/src/App.tsx and backend/main.py's chat(), not qasper_corpus.py)."
    ),
    "routing_wrong_paper": (
        "Same root cause and candidates as routing_no_match above -- both are the "
        "find_paper coarse pre-filter, just two different failure shapes of it "
        "(no candidate vs the wrong candidate)."
    ),
    "repeated_read": (
        "The model re-issued <read> for a paragraph it already read in the same "
        "trajectory. backend/agent_loop.py's tool_result message for a read "
        "currently carries only the paragraph text, nothing stating it was "
        "already seen. Proposed, not applied: in run_episode (backend/agent_loop.py), "
        "track seen para_ids per trajectory and prepend '[already read earlier in "
        "this conversation]' to a repeat read's tool_result -- or add one sentence "
        "to SYSTEM_PROMPT's bullet list: 'never read the same paragraph twice'. "
        "Needs a before/after paired comparison on a larger sample before merging, "
        "per this project's standing rule."
    ),
    "read_lookup_failed": (
        "backend/qasper_corpus.py's read() already got a fix for this in this same "
        "session (digit-extraction fallback for noisy para_id forms like "
        "'para_id:p_1', '[p_39]', 'para_3'), verified against all malformed forms "
        "seen in the 2026-11-29 browser pass. Any row in this bucket is either a "
        "genuinely nonexistent paragraph id (not a formatting issue) or a new "
        "malformed shape the fix doesn't cover -- read the quoted model_output "
        "below before assuming the fix regressed."
    ),
    "format_breakdown": (
        "The trajectory ended repeated_format_error or forced_answer_invalid -- it "
        "never produced a clean, parseable <answer>. Read the final 1-2 raw "
        "model_output strings quoted below for each case before proposing anything: "
        "this project's ACTION_PATTERN already requires exactly one tag per round, "
        "so this bucket is either the model emitting zero/multiple tags (a real "
        "instruction-following miss) or running out of max_tokens mid-tag (a "
        "generation-budget issue, fixed by raising --max-tokens, not the prompt)."
    ),
    "yes_no_non_literal": (
        "SYSTEM_PROMPT in backend/agent_loop.py ALREADY says, explicitly: 'for "
        "yes/no questions, answer exactly \"Yes\" or \"No\"' -- so the fix is NOT "
        "'add an instruction that's missing', that was checked and is false. The "
        "likelier mechanism: FORCE_ANSWER_INSTRUCTION (also in backend/agent_loop.py), "
        "used whenever a trajectory runs out of rounds, repeats 'answer Unanswerable' "
        "but never repeats the yes/no format rule -- by round 5+ the original system "
        "prompt is many turns back in context. Proposed, not applied: add ', and if "
        "it is a yes/no question, answer exactly \"Yes\" or \"No\"' to "
        "FORCE_ANSWER_INSTRUCTION. Check first whether this bucket's rows actually "
        "went through a forced final round (terminated_reason) before assuming this "
        "explains all of them -- if most didn't, the cause is elsewhere and this "
        "specific fix won't help."
    ),
    "wrong_literal_unanswerable": (
        "Same situation as yes_no_non_literal: SYSTEM_PROMPT already explicitly "
        "instructs the literal word 'Unanswerable'. This is confirmed-non-compliance "
        "with an existing instruction, not a missing one, and lines up with the "
        "already-documented, independently-replicated finding (EXPERIMENT_RECORD.md, "
        "2026-11-22 entries) that training specifically hurts unanswerable/yes_no "
        "performance. The likely fix lever is the reward structure, not the prompt: "
        "that same document already names a concrete next experiment (enabling "
        "backend/reward.py's existing but currently default-0.0 retrieval_bonus, or "
        "a dedicated unanswerable-format term) rather than another prompt change on "
        "top of an instruction the model already has and isn't reliably following."
    ),
    "missed_true_unanswerable": (
        "The gold answer is unanswerable, the model did not say so (and did not say "
        "it some other way either -- scored zero), i.e. it likely fabricated a "
        "plausible-sounding answer instead of abstaining. Same cause and fix "
        "pointer as wrong_literal_unanswerable above -- read both buckets together, "
        "they're two shapes of the same unanswerable-handling weakness."
    ),
}

DESCRIPTIONS = {
    "routing_no_match": "find_paper returned no candidate at all",
    "routing_wrong_paper": "find_paper returned the wrong paper (a candidate existed, hint/target known)",
    "repeated_read": "same paragraph <read> more than once in one trajectory",
    "read_lookup_failed": "a <read> call's tool_result was a lookup error",
    "format_breakdown": "trajectory ended repeated_format_error or forced_answer_invalid",
    "yes_no_non_literal": "gold is yes_no but the final answer wasn't exactly \"Yes\"/\"No\"",
    "wrong_literal_unanswerable": "answered literal \"Unanswerable\" but gold is not unanswerable",
    "missed_true_unanswerable": "gold is unanswerable, model scored 0 and didn't abstain in any form",
}


def render(rows: list[dict], buckets: dict[str, list[dict]]) -> str:
    lines = []
    lines.append("# Nova Papers user simulation findings\n")
    lines.append(
        "## Full offline run (scripts/run_user_simulation.py + scripts/analyze_user_simulation.py)\n"
    )
    lines.append(
        f"**N={len(rows)} probes, run directly through `backend.agent_loop.run_episode` against a "
        "live vLLM server (not the browser) -- every round's raw `model_output` text was captured, "
        "which the 2026-11-29 browser-driven pass (see the superseded section below) explicitly "
        "could not see. Every classification below quotes that raw text or a deterministic, "
        "offline-reproducible fact; nothing here is a bare \"model capability\" label with no "
        "supporting evidence.**\n"
    )
    cat_counts = Counter(r["category"] for r in rows)
    lines.append("### Category counts (this run)\n")
    lines.append("| Category | N |\n|---|---:|")
    for cat, n in sorted(cat_counts.items()):
        lines.append(f"| {cat} | {n} |")
    lines.append("")

    lines.append("### Classified failure buckets\n")
    lines.append("| Bucket | What it means | Count | Proposed fix |\n|---|---|---:|---|")
    for bucket, desc in DESCRIPTIONS.items():
        count = len(buckets.get(bucket, []))
        fix = PROPOSALS[bucket].split(".")[0] + "." if count else "(none observed)"
        lines.append(f"| `{bucket}` | {desc} | {count} | {fix} |")
    lines.append("")
    lines.append(
        "Full proposed-fix text (with exact file/instruction targets) and up to 5 quoted "
        "raw examples per non-empty bucket follow below. **None of these fixes have been "
        "applied as part of generating this report** -- each needs its own before/after "
        "comparison before merging, per this project's standing rule (see "
        "`docs/EXPERIMENT_RECORD.md`'s established practice of only merging statistically "
        "validated changes).\n"
    )

    for bucket, desc in DESCRIPTIONS.items():
        items = buckets.get(bucket, [])
        if not items:
            continue
        lines.append(f"#### `{bucket}` ({len(items)} of {len(rows)}) -- {desc}\n")
        lines.append(f"**Proposed fix:** {PROPOSALS[bucket]}\n")
        lines.append("Examples:\n")
        for r in items[:5]:
            last_output = ""
            if r.get("steps"):
                last_output = r["steps"][-1]["model_output"][:400]
            lines.append(
                f"- `{r['probe_id']}` ({r['category']}): final_answer=`{str(r.get('final_answer'))[:200]!r}`, "
                f"terminated_reason=`{r.get('terminated_reason')}`"
            )
            if last_output:
                lines.append(f"  - last round raw output: `{last_output!r}`")
        lines.append("")

    lines.append("### Unclassified rows\n")
    classified_ids = {r["probe_id"] for items in buckets.values() for r in items}
    unclassified = [r for r in rows if r["probe_id"] not in classified_ids]
    lines.append(
        f"{len(unclassified)} of {len(rows)} rows matched none of the rules above. These are "
        "reported as unclassified rather than forced into a bucket -- if this count is large, "
        "the rule set above needs more buckets, not a bigger sample.\n"
    )
    return "\n".join(lines)


def main():
    if not IN_PATH.exists():
        print(f"missing {IN_PATH} -- run scripts.run_user_simulation first", file=sys.stderr)
        sys.exit(1)
    rows = load_rows()
    buckets = classify(rows)
    report = render(rows, buckets)
    existing = OUT_PATH.read_text(encoding="utf-8") if OUT_PATH.exists() else ""
    OUT_PATH.write_text(
        report + "\n\n---\n\n## Superseded: 2026-11-29 browser-driven partial pass\n\n" + existing,
        encoding="utf-8",
    )
    print(f"wrote {OUT_PATH} ({len(rows)} probes, {sum(len(v) for v in buckets.values())} bucketed events)")


if __name__ == "__main__":
    main()
