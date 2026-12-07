import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import analyze_user_simulation as analyze
from scripts import run_user_simulation as runner


def _invoke(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["run_user_simulation", *map(str, argv)])
    runner.main()


@pytest.fixture
def simulation_args(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "papers.jsonl").write_text("")
    (corpus / "questions.jsonl").write_text("")
    questions = tmp_path / "probes.jsonl"
    questions.write_text("".join(json.dumps({
        "probe_id": f"empty-{i}", "category": "input_edge", "question": " "
    }) + "\n" for i in range(2)))
    return ["--questions", questions, "--corpus", corpus,
            "--base-url", "http://127.0.0.1:24190", "--model", "adapter",
            "--out", tmp_path / "results.jsonl"]


def test_resume_survives_a_new_job_port(monkeypatch, simulation_args):
    _invoke(monkeypatch, [*simulation_args, "--limit", "1"])
    simulation_args[simulation_args.index("--base-url") + 1] = "http://127.0.0.1:22872"
    _invoke(monkeypatch, simulation_args)
    rows = [json.loads(s) for s in Path(simulation_args[-1]).read_text().splitlines()]
    assert [r["probe_id"] for r in rows] == ["empty-0", "empty-1"]


@pytest.mark.parametrize("option,value", [
    ("--max-tokens", "300"), ("--model", "different-adapter"), ("--temperature", "0.7"),
])
def test_resume_rejects_changed_generation_config(monkeypatch, simulation_args, option, value):
    _invoke(monkeypatch, [*simulation_args, "--limit", "1"])
    before = Path(simulation_args[-1]).read_bytes()
    with pytest.raises(SystemExit, match="run_config"):
        _invoke(monkeypatch, [*simulation_args, option, value])
    assert Path(simulation_args[-1]).read_bytes() == before


def test_resume_checks_every_record_not_just_first(monkeypatch, simulation_args):
    _invoke(monkeypatch, simulation_args)
    out = Path(simulation_args[-1])
    rows = [json.loads(s) for s in out.read_text().splitlines()]
    rows[1]["run_config"]["model"] = "other-model"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    before = out.read_bytes()
    with pytest.raises(SystemExit, match="run_config"):
        _invoke(monkeypatch, simulation_args)
    assert out.read_bytes() == before


def test_legacy_resume_requires_explicit_acknowledgment(monkeypatch, simulation_args, capsys):
    out = Path(simulation_args[-1])
    out.write_text(json.dumps({"probe_id": "empty-0"}) + "\n")
    before = out.read_bytes()
    with pytest.raises(SystemExit, match="legacy"):
        _invoke(monkeypatch, simulation_args)
    assert out.read_bytes() == before
    _invoke(monkeypatch, [*simulation_args, "--allow-legacy-resume"])
    assert "unverified" in capsys.readouterr().err.lower()
    assert len(out.read_text().splitlines()) == 2
    assert "run_config" not in json.loads(out.read_text().splitlines()[0])


def test_resume_fingerprints_checkpoint_contents(monkeypatch, simulation_args, tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "adapter_config.json").write_text('{"base_model_name_or_path":"base"}')
    weights = checkpoint / "adapter_model.safetensors"
    weights.write_bytes(b"first weights")
    args = [*simulation_args, "--checkpoint", checkpoint]
    _invoke(monkeypatch, [*args, "--limit", "1"])
    weights.write_bytes(b"other weights")
    with pytest.raises(SystemExit, match="run_config"):
        _invoke(monkeypatch, args)


def test_resume_rejects_changed_question_text(monkeypatch, simulation_args):
    _invoke(monkeypatch, [*simulation_args, "--limit", "1"])
    path = Path(simulation_args[1])
    path.write_text(path.read_text().replace('"question": " "', '"question": "  "'))
    with pytest.raises(SystemExit, match="run_config"):
        _invoke(monkeypatch, simulation_args)


@pytest.mark.parametrize("argument,result,want", [
    ("para_id:p_1", "<information>[p_1] (Intro) evidence</information>", 1.0),
    ("round 2 para_id:p_1", "[p_1] (Intro) evidence", 1.0),
    ("p_1", "<information>[error] p_1 not found</information>", 0.0),
    ("p_1", None, 0.0),
    ("p_1", "[p_2] (Intro) different paragraph", 0.0),
    ("p_1", "[p_1] (Intro) a literal [error] marker in the paper", 1.0),
])
def test_evidence_score_uses_successful_returned_id(argument, result, want):
    row = {"expected": {"answers": [{
        "answer_type": "extractive", "answer_text": "evidence", "evidence_para_ids": ["p_1"]
    }]}}
    trajectory = SimpleNamespace(final_answer="evidence", terminated_reason="answered", steps=[
        SimpleNamespace(action=SimpleNamespace(kind="read", content=argument), tool_result=result)
    ])
    assert runner._score(row, trajectory, "paper")["evidence_f1_seen"] == want


def test_invalid_answer_still_has_zero_score_for_gold_probe():
    row = {"expected": {"answers": [{"answer_type": "yes_no", "answer_text": "Yes"}]}}
    trajectory = SimpleNamespace(final_answer=None, terminated_reason="forced_answer_invalid", steps=[])
    assert runner._score(row, trajectory, "paper")["answer_f1"] == 0.0


def test_zero_literal_f1_is_labeled_without_hallucination_claim():
    row = {"probe_id": "ua", "category": "unanswerable", "gold_is_unanswerable": True,
           "literal_unanswerable": False, "answer_f1": 0.0, "terminated_reason": "answered",
           "final_answer": "The paper does not provide this information.", "steps": []}
    buckets = analyze.classify([row])
    assert buckets.get("unanswerable_nonliteral_zero_f1") == [row]
    assert "missed_true_unanswerable" not in buckets
    report = analyze.render([row], buckets).lower()
    assert "likely fabricated" not in report
    assert "didn't abstain in any form" not in report
    assert "manual" in report


def test_tool_diagnosis_quotes_the_failing_step_not_only_last_answer():
    row = {"probe_id": "read-error", "category": "vague", "final_answer": "Unanswerable",
           "terminated_reason": "answered", "steps": [
               {"round_index": 3, "action_kind": "read", "action_content": "para_10",
                "model_output": "<read>para_10</read>", "tool_result": "[error] para_10 not found"},
               {"round_index": 6, "action_kind": "answer", "action_content": "Unanswerable",
                "model_output": "<answer>Unanswerable</answer>", "tool_result": None},
           ]}
    report = analyze.render([row], analyze.classify([row]))
    assert "<read>para_10</read>" in report
    assert "[error] para_10 not found" in report


def test_error_marker_inside_returned_paragraph_is_not_lookup_failure():
    row = {"probe_id": "read-success", "category": "ideal", "final_answer": "evidence",
           "terminated_reason": "answered", "steps": [
               {"round_index": 2, "action_kind": "read", "action_content": "p_1",
                "model_output": "<read>p_1</read>",
                "tool_result": "<information>[p_1] (Intro) a literal [error] marker in the paper</information>"},
           ]}
    assert not analyze.classify([row]).get("read_lookup_failed")


def test_report_regeneration_is_idempotent_and_preserves_manual_reports(tmp_path, monkeypatch):
    source = tmp_path / "rows.jsonl"
    questions = tmp_path / "questions.jsonl"
    source.write_text(json.dumps({"probe_id": "a", "category": "ideal", "question": "Q?",
        "no_match": False, "picked_paper_id": "p", "final_answer": "Yes",
        "terminated_reason": "answered", "steps": []}) + "\n")
    questions.write_text(json.dumps({"probe_id": "a", "category": "ideal", "question": "Q?",
        "expected": {"answers": [{"answer_type": "yes_no", "answer_text": "Yes"}]}}) + "\n")
    manual = tmp_path / "USER_SIMULATION_FINDINGS.md"
    browser = tmp_path / "USER_SIMULATION_BROWSER_2026-11-29.md"
    manual.write_text("Reviewed manual report\n")
    browser.write_text("Complete browser report\n")
    out = tmp_path / "USER_SIMULATION_AUTOMATED.md"
    monkeypatch.setattr(analyze, "IN_PATH", source)
    monkeypatch.setattr(analyze, "OUT_PATH", out)
    monkeypatch.setattr(sys, "argv", ["analyze_user_simulation", "--input", str(source),
        "--questions", str(questions), "--out", str(out)])
    analyze.main()
    first = out.read_bytes()
    analyze.main()
    assert out.read_bytes() == first
    assert manual.read_text() == "Reviewed manual report\n"
    assert browser.read_text() == "Complete browser report\n"
    assert "Superseded" not in out.read_text()


def test_rescoring_preserves_raw_and_includes_failed_gold(tmp_path, monkeypatch):
    evidence = Path(__file__).resolve().parents[1] / "eval/user_simulation_results/carc-15622872"
    source = evidence / "eval/results/user_simulation_full.jsonl"
    before = source.read_bytes()
    derived = tmp_path / "rescored.jsonl"
    out = tmp_path / "report.md"
    monkeypatch.setattr(analyze, "IN_PATH", source)
    monkeypatch.setattr(analyze, "OUT_PATH", out)
    monkeypatch.setattr(sys, "argv", ["analyze_user_simulation", "--input", str(source),
        "--questions", str(evidence / "eval/user_simulation_questions.jsonl"),
        "--out", str(out), "--scored-out", str(derived)])
    analyze.main()
    rows = {r["probe_id"]: r for r in map(json.loads, derived.read_text().splitlines())}
    assert len(rows) == 140
    assert sum("answer_f1" in r for r in rows.values()) == 80
    assert rows["yes_no-06"]["evidence_f1_seen"] == 1.0
    assert rows["typos-10"]["answer_f1"] == 0.0
    assert "0.1766" in out.read_text()
    assert source.read_bytes() == before


@pytest.mark.parametrize("destination", ["input", "questions", "manual", "same-output"])
def test_analyzer_refuses_destructive_output_paths(tmp_path, monkeypatch, destination):
    source = tmp_path / "raw.jsonl"
    questions = tmp_path / "questions.jsonl"
    source.write_text("raw input must survive\n")
    questions.write_text("questions must survive\n")
    manual = analyze.ROOT / "docs/USER_SIMULATION_FINDINGS.md"
    before = manual.read_bytes()
    out = {"input": source, "questions": questions, "manual": manual,
           "same-output": tmp_path / "generated.md"}[destination]
    argv = ["analyze_user_simulation", "--input", str(source), "--questions", str(questions), "--out", str(out)]
    if destination == "same-output":
        argv += ["--scored-out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        analyze.main()
    assert source.read_text() == "raw input must survive\n"
    assert questions.read_text() == "questions must survive\n"
    assert manual.read_bytes() == before
