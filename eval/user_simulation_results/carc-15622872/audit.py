import hashlib
import importlib.util
import json
import statistics
from collections import Counter
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent
REPO = BUNDLE.parents[2]
ROOT = BUNDLE
spec = importlib.util.spec_from_file_location('metrics', REPO / 'backend/qasper_metrics.py')
metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)
spec = importlib.util.spec_from_file_location('analyzer', BUNDLE / 'scripts/analyze_user_simulation.py')
analyzer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyzer)

def load(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]

questions = load(BUNDLE / 'eval/user_simulation_questions.jsonl')
rows = load(BUNDLE / 'eval/results/user_simulation_full.jsonl')
qs = {q['probe_id']: q for q in questions}
assert len(rows) == len({r['probe_id'] for r in rows}) == len(qs) == 140
assert {r['probe_id'] for r in rows} == set(qs)
assert all(r['question'] == qs[r['probe_id']]['question'] for r in rows)
scores = {}
for r in rows:
    expected = qs[r['probe_id']].get('expected')
    if expected is None:
        continue
    groups = [c['answers'] for c in expected['components']] if 'components' in expected else [expected['answers']]
    score = statistics.fmean(metrics.answer_f1(r.get('final_answer'), answers) for answers in groups)
    if 'answer_f1' in r:
        assert abs(score - r['answer_f1']) < 1e-12
    scores[r['probe_id']] = score

categories = []
for cat in dict.fromkeys(r['category'] for r in rows):
    items = [r for r in rows if r['category'] == cat]
    gold = [scores[r['probe_id']] for r in items if r['probe_id'] in scores]
    target = [r for r in items if 'paper_match' in r]
    categories.append(dict(category=cat, n=len(items), gold_n=len(gold),
        answer_f1=statistics.fmean(gold) if gold else None,
        paper_match_n=sum(r['paper_match'] for r in target), target_n=len(target),
        answered=sum(r.get('terminated_reason') == 'answered' for r in items),
        invalid=sum(r.get('terminated_reason') == 'forced_answer_invalid' for r in items),
        no_match=sum(bool(r.get('no_match')) for r in items),
        read_calls=sum(r.get('read_count', 0) for r in items)))

buckets = analyzer.classify(rows)
summary = dict(n=len(rows), unique_ids=len(qs), all_questions_match=True,
    raw_model_outputs=sum(bool(s['model_output']) for r in rows for s in r.get('steps', [])),
    run_config_records=sum('run_config' in r for r in rows),
    termination=dict(Counter('no_match' if r.get('no_match') else r['terminated_reason'] for r in rows)),
    actions=dict(Counter(str(s['action_kind']) for r in rows for s in r.get('steps', []))),
    gold_n=len(scores), failure_inclusive_answer_f1=statistics.fmean(scores.values()),
    stored_score_n=sum('answer_f1' in r for r in rows),
    stored_score_only_mean=statistics.fmean(r['answer_f1'] for r in rows if 'answer_f1' in r),
    categories=categories,
    original_analyzer_buckets={k: [r['probe_id'] for r in v] for k, v in buckets.items()},
    sha256={str(p.relative_to(BUNDLE)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [BUNDLE / name for name in (
            'eval/results/user_simulation_full.jsonl', 'eval/user_simulation_questions.jsonl',
            'scripts/run_user_simulation.py', 'scripts/analyze_user_simulation.py',
            'backend/qasper_corpus.py', 'user-sim_15622872.log')] })
(ROOT / 'audit-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps({k: v for k, v in summary.items() if k not in ('categories', 'sha256', 'original_analyzer_buckets')}, indent=2))
print('All stored answer F1 values match independent recomputation.')
