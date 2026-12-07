"""Runs every probe in eval/user_simulation_questions.jsonl through the
*real* production path (QasperCorpus.find_paper -> backend.agent_loop.run_episode
-> backend.vllm_client.VLLMModelClient), not the browser, so every round's raw
model output text is captured -- the thing the 2026-11-29 browser-driven pass
(docs/USER_SIMULATION_BROWSER_2026-11-29.md) explicitly could not see.

Prerequisite: a vLLM server already serving the trained checkpoint (same
invocation as scripts/carc_run_demo_loadtest.sh), reachable at --base-url.

Usage (from the repo root, after vLLM is up):
    python -m scripts.run_user_simulation --base-url http://127.0.0.1:8000 --model p1-data1000-step1000

Resumable: already-recorded probe_ids in --out are skipped, so a job that
hits CARC's time limit partway through can be resubmitted as-is and picks up
where it left off, the same way scripts/load_test_api.py's output is handled.
The server endpoint is metadata, not run identity. Pass --checkpoint and
--base-model to record the adapter content hash and declared base identifier.
Older rows with incomplete configuration require --allow-legacy-resume and
remain explicitly unverified; the flag never overrides known mismatches.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

from backend.agent_loop import run_episode
from backend.qasper_corpus import QasperCorpus
from backend.qasper_metrics import answer_f1, evidence_f1
from backend.vllm_client import VLLMModelClient


def _literal_yes_no(text: str) -> str | None:
    t = text.strip().rstrip(".! ").lower()
    if t == "yes":
        return "yes"
    if t == "no":
        return "no"
    return None


def _literal_unanswerable(text: str) -> bool:
    return text.strip().rstrip(".! ").lower() == "unanswerable"


def _score(row: dict, trajectory, picked_paper_id: str | None) -> dict:
    expected = row.get("expected")
    final_answer = trajectory.final_answer
    out = {
        "picked_paper_id": picked_paper_id,
        "terminated_reason": trajectory.terminated_reason,
        "final_answer": final_answer,
    }
    target = row.get("paper_id_hint") or row.get("target_paper_id")
    if target is not None:
        out["paper_match"] = picked_paper_id == target
    if expected is not None:
        # "compound" probes (two source questions merged into one) carry
        # expected["components"] = [{"answers": [...]}, {"answers": [...]}]
        # instead of a flat expected["answers"] -- every other category with
        # a non-null `expected` uses the flat form. Score compound as the
        # mean of each component's F1 against the same single final_answer:
        # a rough coverage measure, not a validated compound-answer metric
        # (matches the convention already stated for this category in
        # docs/USER_SIMULATION_FINDINGS.md).
        if "components" in expected:
            components = expected["components"]
            if not components:
                return out  # no sub-questions to score against; leave out answer_f1 etc.
            answers = [a for c in components for a in c["answers"]]
            out["answer_f1"] = sum(answer_f1(final_answer, c["answers"]) for c in components) / len(components)
        else:
            answers = expected["answers"]
            out["answer_f1"] = answer_f1(final_answer, answers)
        gold_types = {a["answer_type"] for a in answers}
        out["gold_answer_types"] = sorted(gold_types)
        out["literal_unanswerable"] = _literal_unanswerable(final_answer or "")
        out["gold_is_unanswerable"] = "unanswerable" in gold_types
        out["wrong_unanswerable"] = out["literal_unanswerable"] and "unanswerable" not in gold_types
        if "yes_no" in gold_types and final_answer is not None:
            out["yes_no_literal"] = _literal_yes_no(final_answer)
            out["yes_no_format_ok"] = out["yes_no_literal"] is not None
        # Score the actual returned paragraph, not a noisy/guessed argument.
        evidence_seen = set()
        for step in trajectory.steps:
            if step.action.kind != "read" or not step.tool_result:
                continue
            match = re.match(r"\s*(?:<information>)?\s*\[(p_\d+)\]", step.tool_result)
            if match:
                evidence_seen.add(match.group(1))
        out["evidence_f1_seen"] = evidence_f1(evidence_seen, answers)
    return out


def _fingerprint(paths: list[Path]) -> str:
    files = []
    for path in sorted(paths):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        files.append((path.name, digest.hexdigest()))
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def _run_config(args) -> dict:
    checkpoint_hash = None
    if args.checkpoint:
        checkpoint = Path(args.checkpoint)
        weights = [*checkpoint.glob("adapter_model*.safetensors"), *checkpoint.glob("adapter_model*.bin")]
        if not weights or not (checkpoint / "adapter_config.json").is_file():
            raise SystemExit("--checkpoint must contain adapter_config.json and adapter_model weights")
        checkpoint_hash = _fingerprint([checkpoint / "adapter_config.json", *weights])
    else:
        print("WARNING: checkpoint weights unverified; use --checkpoint for a local adapter.", file=sys.stderr)
    return {
        "schema_version": 2, "model": args.model, "base_model": args.base_model,
        "temperature": args.temperature, "max_tokens": args.max_tokens,
        "checkpoint_sha256": checkpoint_hash,
        "questions_sha256": _fingerprint([Path(args.questions)]),
        "corpus_sha256": _fingerprint([Path(args.corpus) / name for name in ("papers.jsonl", "questions.jsonl")]),
        "inference_sha256": _fingerprint([ROOT / "backend" / name for name in (
            "agent_loop.py", "qasper_corpus.py", "retrieval.py", "vllm_client.py")]),
    }


def _resume_ids(existing: list[dict], config: dict, allow_legacy: bool) -> set[str]:
    done = set()
    legacy = False
    for record in existing:
        if record["probe_id"] in done:
            raise SystemExit("duplicate probe_id in existing output; inspect before resuming")
        done.add(record["probe_id"])
        prior = record.get("run_config")
        if prior is not None and prior.get("schema_version") == 2:
            if prior != config:
                raise SystemExit("different run_config; pass a different --out instead")
        else:
            legacy = True
            # Even an explicit legacy override must not ignore known mismatches.
            if prior and any(prior[k] != config[k] for k in prior.keys() & config.keys()):
                raise SystemExit("different legacy run_config; pass a different --out instead")
    if legacy:
        if not allow_legacy:
            raise SystemExit("legacy results have incomplete run_config; use a new --out or explicitly --allow-legacy-resume")
        print("WARNING: legacy records remain unverified; no provenance has been backfilled.", file=sys.stderr)
    return done


def _step_dump(step) -> dict:
    return {
        "round_index": step.round_index,
        "model_output": step.model_output,
        "action_kind": step.action.kind,
        "action_content": step.action.content,
        "action_error": step.action.error,
        "tool_result": step.tool_result,
        "duration_ms": step.duration_ms,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--questions", default="eval/user_simulation_questions.jsonl")
    p.add_argument("--corpus", default="corpus/qasper")
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--checkpoint", help="Local LoRA adapter directory to fingerprint for safe resume.")
    p.add_argument("--base-model", help="Base model identifier used by the external server.")
    p.add_argument("--allow-legacy-resume", action="store_true",
                   help="Explicitly accept unknown configuration of older rows; never backfill it.")
    p.add_argument("--temperature", type=float, default=0.0,
                    help="0.0 (default) for a reproducible, deterministic diagnostic pass.")
    p.add_argument("--max-tokens", type=int, default=500)
    p.add_argument("--out", default="eval/results/user_simulation_full.jsonl")
    p.add_argument("--limit", type=int, default=None, help="only run the first N rows (smoke-test)")
    args = p.parse_args()

    rows = [json.loads(l) for l in open(args.questions, encoding="utf-8") if l.strip()]
    if len({r["probe_id"] for r in rows}) != len(rows):
        raise SystemExit("duplicate probe_id in question file")
    all_ids = {r["probe_id"] for r in rows}
    if args.limit:
        rows = rows[: args.limit]

    run_config = _run_config(args)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        existing = [json.loads(l) for l in open(out_path, encoding="utf-8") if l.strip()]
        done = _resume_ids(existing, run_config, args.allow_legacy_resume)
        if not done <= all_ids:
            raise SystemExit("existing output contains probe_ids absent from the question file")
        print(f"resuming: {len(done)} probes already recorded in {out_path}")

    corpus = QasperCorpus(Path(args.corpus))
    client = VLLMModelClient(args.base_url, args.model, temperature=args.temperature, max_tokens=args.max_tokens)
    with open(out_path, "a", encoding="utf-8") as out_f:
        for i, row in enumerate(rows, 1):
            probe_id = row["probe_id"]
            if probe_id in done:
                continue
            t0 = time.monotonic()
            paper_id = corpus.find_paper(row["question"])
            record = {
                "probe_id": probe_id, "category": row["category"], "question": row["question"],
                "paper_id_hint": row.get("paper_id_hint"), "target_paper_id": row.get("target_paper_id"),
                "session_id": row.get("session_id"), "turn": row.get("turn"),
                "run_config": run_config,
                "run_metadata": {"base_url": args.base_url, "checkpoint_path": args.checkpoint},
            }
            if paper_id is None:
                record["no_match"] = True
                record["latency_s"] = time.monotonic() - t0
            else:
                trajectory = run_episode(
                    question_id=probe_id, question=row["question"], paper_id=paper_id,
                    corpus=corpus, model=client,
                )
                record["no_match"] = False
                record["steps"] = [_step_dump(s) for s in trajectory.steps]
                record["rounds"] = len(trajectory.steps)
                record["read_count"] = sum(1 for s in trajectory.steps if s.action.kind == "read")
                record["search_count"] = sum(1 for s in trajectory.steps if s.action.kind == "search")
                record["judge_or_format_error_count"] = sum(
                    1 for s in trajectory.steps if s.action.kind in (None, "judge")
                )
                record.update(_score(row, trajectory, paper_id))
                record["latency_s"] = time.monotonic() - t0
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()
            print(f"[{i}/{len(rows)}] {probe_id} ({row['category']}) -- "
                  f"{'no_match' if record['no_match'] else record.get('terminated_reason')} "
                  f"in {record['latency_s']:.1f}s")

    client.close()
    print(f"done. wrote {out_path}")


if __name__ == "__main__":
    main()
