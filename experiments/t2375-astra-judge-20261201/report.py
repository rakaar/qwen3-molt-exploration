"""Verify the blind predictions against the archived plan and produce paired scores."""
from collections import Counter, defaultdict
import csv
import json
from run import EFFORT, MODEL, OUTPUT, ROOT, SOURCE, prompt_key

STUDY = ROOT / 'experiments/t2375-full-lookahead-20261122'
rows = [json.loads(line) for line in SOURCE.read_text().splitlines()]
plan = json.loads((STUDY / 'heldout-plan.json').read_text())
cases = {(r['method'], r['row_index']): r for r in plan['cases']}
predictions = {}
for line in OUTPUT.read_text().splitlines():
    r = json.loads(line)
    assert r['model'] == MODEL and r['reasoning_effort'] == EFFORT
    assert r['response'] in ('[0]', '[1]') and r['prompt_sha256'] not in predictions
    predictions[r['prompt_sha256']] = r['response'] == '[1]'
assert len(predictions) == 250

paired = []
scores = defaultdict(Counter)
seen = set()
for r in rows:
    if r['arm'] != 'candidate':
        continue
    method, idx = key = r['method'], r['row_index']
    assert key not in seen
    seen.add(key)
    c = cases[key]
    assert r['messages'] == c['candidate_messages'] and r['activating'] == c['activating']
    assert r['messages'][-1]['content'].startswith('Latent explanation: ' + plan['candidate_explanation'] + '\n')
    label, qwen = r['activating'], r['prediction']
    assert type(label) is bool and type(qwen) is bool
    digest = prompt_key(r['messages'])
    astra = predictions[digest]
    sc = scores[method]
    sc['n'] += 1
    sc['activating'] += label
    sc['qwen_correct'] += qwen == label
    sc['astra_correct'] += astra == label
    sc['corrected'] += qwen != label and astra == label
    sc['regressed'] += qwen == label and astra != label
    paired.append(dict(method=method, row_index=idx, prompt_sha256=digest, label=int(label),
                       qwen_prediction=int(qwen), astra_prediction=int(astra)))
assert seen == set(cases) and len(seen) == 300
assert {r['prompt_sha256'] for r in paired} == set(predictions)
baseline = json.loads((SOURCE.parent / 'comparison.json').read_text())['methods']
assert set(scores) == set(baseline)
for method, sc in scores.items():
    assert sc['n'] == 100 and sc['activating'] == 50
    assert sc['qwen_correct'] == baseline[method]['scores']['candidate_extended']
    assert sc['astra_correct'] - sc['qwen_correct'] == sc['corrected'] - sc['regressed']
with (OUTPUT.parent / 'paired-scores.csv').open('w', newline='') as out:
    writer = csv.DictWriter(out, fieldnames=list(paired[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(paired)
summary = dict(model=MODEL, reasoning_effort=EFFORT, distinct_prompts=len(predictions), methods=scores)
(OUTPUT.parent / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(scores, indent=2))
