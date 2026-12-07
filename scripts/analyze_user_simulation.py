"""Re-score saved traces and render observable symptoms, without running a model.

Writes a separate automated report; never appends or rewrites manual/browser reports.
Use --scored-out to save derived scores while preserving the original input JSONL.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_user_simulation import _score

IN_PATH = ROOT / "eval/results/user_simulation_full.jsonl"
OUT_PATH = ROOT / "docs/USER_SIMULATION_AUTOMATED.md"


def load_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len({r["probe_id"] for r in rows}) != len(rows):
        raise ValueError(f"duplicate probe_id in {path}")
    return rows


def rescore(rows: list[dict], questions: list[dict]) -> list[dict]:
    questions_by_id = {q["probe_id"]: q for q in questions}
    scored = []
    score_keys = ("answer_f1", "evidence_f1_seen", "gold_answer_types", "literal_unanswerable",
                  "gold_is_unanswerable", "wrong_unanswerable", "yes_no_literal", "yes_no_format_ok")
    for row in rows:
        question = questions_by_id.get(row["probe_id"])
        if question is None or row["question"] != question["question"] or row["category"] != question["category"]:
            raise ValueError(f"probe identity/question mismatch: {row['probe_id']}")
        derived = {k: v for k, v in row.items() if k not in score_keys}
        steps = [SimpleNamespace(
            action=SimpleNamespace(kind=s["action_kind"], content=s.get("action_content")),
            tool_result=s.get("tool_result"),
        ) for s in row.get("steps", [])]
        trajectory = SimpleNamespace(final_answer=row.get("final_answer"),
            terminated_reason=row.get("terminated_reason"), steps=steps)
        derived.update(_score(question, trajectory, row.get("picked_paper_id")))
        derived["score_version"] = "returned-read-id-v2"
        scored.append(derived)
    return scored


def _read_failed(step: dict) -> bool:
    return step["action_kind"] == "read" and bool(
        re.match(r"\s*(?:<information>)?\s*\[error\]", step.get("tool_result") or ""))


def classify(rows: list[dict]) -> dict[str, list[dict]]:
    buckets = defaultdict(list)
    for r in rows:
        if r.get("no_match"):
            buckets["routing_no_match"].append(r)
            continue
        if r.get("paper_match") is False:
            buckets["routing_wrong_paper"].append(r)
        steps = r.get("steps", [])
        reads = [s["action_content"] for s in steps if s["action_kind"] == "read"]
        if len(reads) != len(set(reads)):
            buckets["repeated_read"].append(r)
        if any(_read_failed(s) for s in steps):
            buckets["read_lookup_failed"].append(r)
        if r.get("terminated_reason") in ("repeated_format_error", "forced_answer_invalid"):
            buckets["format_breakdown"].append(r)
        if r.get("yes_no_format_ok") is False:
            buckets["yes_no_non_literal"].append(r)
        if r.get("wrong_unanswerable"):
            buckets["wrong_literal_unanswerable"].append(r)
        if (r.get("final_answer") is not None and r.get("gold_is_unanswerable")
                and not r.get("literal_unanswerable") and r.get("answer_f1") == 0):
            buckets["unanswerable_nonliteral_zero_f1"].append(r)
    return buckets


DESCRIPTIONS = {
    "routing_no_match": "No paper candidate; may be appropriate for unidentifiable input",
    "routing_wrong_paper": "Selected paper differs from the stored target, which may be hidden from the app",
    "repeated_read": "Identical read argument repeated within one independent episode",
    "read_lookup_failed": "At least one read returned an explicit lookup error",
    "format_breakdown": "No accepted answer after format/forced-turn failure",
    "yes_no_non_literal": "Gold includes yes/no, but the answer is not a literal Yes/No",
    "wrong_literal_unanswerable": "Literal Unanswerable differs from the supplied answerable gold",
    "unanswerable_nonliteral_zero_f1": "Unanswerable gold, nonliteral answer, zero token F1; semantics unreviewed",
}
PROPOSALS = {
    "routing_no_match": "Check whether the input identifies any paper before calling this a retrieval failure. No algorithm change is validated by this bucket.",
    "routing_wrong_paper": "Inspect visible title information and the actual query. A hidden gold target alone does not establish a routing bug. Clarification remains an untested UX option.",
    "repeated_read": "Inspect returned evidence and the reason for the repeat. This symptom alone does not validate a prompt or loop change.",
    "read_lookup_failed": "Inspect the failing read argument, returned error, and runtime source version. Distinguish an absent paragraph from normalization defects before proposing a fix.",
    "format_breakdown": "Inspect the raw failing turn for a missing wrapper, multiple tags, or truncation. Do not infer token exhaustion without supporting output. Model-facing changes require a controlled comparison.",
    "yes_no_non_literal": "Separate ordinary turns from forced final turns. Nonliteral wording is a format symptom, not proof of an incorrect semantic answer or a missing forced-turn instruction.",
    "wrong_literal_unanswerable": "Inspect routing and available evidence. This is a gold-relative answer error, not a violation of the literal Unanswerable format. Reward causality is not established.",
    "unanswerable_nonliteral_zero_f1": "Manual review required: zero token F1 cannot distinguish semantic abstention, speculative wording, and a nonresponsive answer. Do not automatically label hallucination or propose a reward change.",
}


def _relevant_steps(bucket: str, row: dict) -> list[dict]:
    steps = row.get("steps", [])
    if bucket == "read_lookup_failed":
        return [s for s in steps if _read_failed(s)]
    if bucket == "repeated_read":
        return [s for s in steps if s["action_kind"] == "read"]
    return steps[-2:] if bucket == "format_breakdown" else steps[-1:]


def render(rows: list[dict], buckets: dict[str, list[dict]]) -> str:
    lines = ["# Nova Papers automated trace analysis", "",
        "Generated from saved traces; no inference or model-facing changes were made.", "",
        "See the [manual review](USER_SIMULATION_FINDINGS.md) and the separately preserved "
        "[complete browser report](USER_SIMULATION_BROWSER_2026-11-29.md). "
        "This file is replaced on regeneration; those reports are never concatenated.", "",
        "## Execution and scoring limits", "",
        f"- {len(rows)} unique saved probes. Repeated source questions are not independent trials.",
        f"- {sum('run_config' not in r for r in rows)} rows lack run_config; model/code identity is not inferred or backfilled.",
        "- Offline run_episode traces bypass browser/API validation. Session/turn metadata does not supply conversation history.",
        "- Counts are symptoms, not causal diagnoses or verified fixes. Buckets overlap; unmatched rows are not automatically failures.",
        "- F1 includes failed gold-bearing answers as zero. Compound F1 is rough component coverage; it is not validated compound correctness.",
        "- evidence_f1_seen uses actual successful read-result IDs. Empty predicted/gold sets can score 1 without a read; it is not a read-usage rate.", "",
        "## Category results", "",
        "| Category | N | Answered | Invalid | No match | Target matched | Gold N | Answer F1 | Reads |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for cat in dict.fromkeys(r["category"] for r in rows):
        items = [r for r in rows if r["category"] == cat]
        gold = [r["answer_f1"] for r in items if "answer_f1" in r]
        targets = [r for r in items if "paper_match" in r]
        counts = Counter("no_match" if r.get("no_match") else r.get("terminated_reason") for r in items)
        target = f"{sum(r['paper_match'] for r in targets)}/{len(targets)}" if targets else "—"
        f1 = f"{sum(gold) / len(gold):.4f}" if gold else "—"
        lines.append(f"| {cat} | {len(items)} | {counts['answered']} | "
            f"{counts['forced_answer_invalid'] + counts['repeated_format_error']} | {counts['no_match']} | "
            f"{target} | {len(gold)} | {f1} | {sum(r.get('read_count', 0) for r in items)} |")
    gold = [r["answer_f1"] for r in rows if "answer_f1" in r]
    if gold:
        lines.extend(["", f"All {len(gold)} gold-bearing probes: **Answer F1 = {sum(gold) / len(gold):.4f}** (failures included)."])
    lines.extend(["", "## Observable symptom buckets", "",
        "| Bucket | Description | Count |", "|---|---|---:|"])
    for key, description in DESCRIPTIONS.items():
        lines.append(f"| `{key}` | {description} | {len(buckets.get(key, []))} |")
    for key, description in DESCRIPTIONS.items():
        items = buckets.get(key, [])
        if not items:
            continue
        lines.extend(["", f"### `{key}`", "", PROPOSALS[key], ""])
        for row in items[:5]:
            lines.extend([f"#### `{row['probe_id']}`", "",
                f"Final answer: {json.dumps(row.get('final_answer'), ensure_ascii=False)}", ""])
            for step in _relevant_steps(key, row):
                lines.extend([f"Round {step['round_index']} raw model output:", "", "```text",
                    step.get("model_output") or "", "```", ""])
                if step.get("tool_result"):
                    lines.extend(["Tool result (first 1000 characters):", "", "```text",
                        step["tool_result"][:1000].rstrip(), "```", ""])
    classified = {r["probe_id"] for items in buckets.values() for r in items}
    lines.extend(["", f"{len(rows) - len(classified)} rows match none of these rules. This is not a failure count.", ""])
    return "\n".join(line.rstrip() for line in lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=IN_PATH)
    parser.add_argument("--questions", type=Path, default=ROOT / "eval/user_simulation_questions.jsonl")
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--scored-out", type=Path, help="Optional derived JSONL; original inputs remain unchanged.")
    args = parser.parse_args()
    protected = {args.input.resolve(), args.questions.resolve(),
        (ROOT / "docs/USER_SIMULATION_FINDINGS.md").resolve(),
        (ROOT / "docs/USER_SIMULATION_BROWSER_2026-11-29.md").resolve()}
    outputs = [args.out] + ([args.scored_out] if args.scored_out else [])
    if any(p.resolve() in protected for p in outputs) or len({p.resolve() for p in outputs}) != len(outputs):
        parser.error("outputs must be separate from raw inputs and manual/browser reports")
    rows = rescore(load_rows(args.input), load_rows(args.questions))
    report = render(rows, classify(rows))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    if args.scored_out:
        args.scored_out.parent.mkdir(parents=True, exist_ok=True)
        args.scored_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"wrote {args.out} ({len(rows)} probes; raw input unchanged)")


if __name__ == "__main__":
    main()
