"""Render the score table and every revised-description, extended-context error."""
import json
from collections import Counter
from html import escape
from pathlib import Path

SITE = Path(__file__).resolve().parent
ROOT = SITE.parents[1]
RESULT = ROOT / 'results/2026-11-22-t2375-full-lookahead'
STUDY = ROOT / 'experiments/t2375-full-lookahead-20261122'
NAMES = {'detection':'Detection', 'fuzz':'Fuzz', 'active_fuzz':'Active Fuzz'}
# Short titles for the unique passages, keyed by original scorer and zero-based row.
TITLES = {
    ('detection',9): 'A poetry award in 2011', ('detection',26): 'A football rivalry ends in 2011',
    ('fuzz',98): 'October and November harvest festivals', ('active_fuzz',42): 'The comma after “salsa” in recipe 10',
    ('detection',14): 'A Veterans Day ceremony', ('detection',18): 'A survey on serving sizes',
    ('detection',34): 'Shopping before and after Thanksgiving', ('detection',38): 'A list of reflective writing prompts',
    ('detection',50): 'A diner bill of $17', ('detection',87): 'The first item in a list of indoor activities',
    ('detection',90): 'A robbery in September 2001', ('detection',96): 'Brisbane’s weekend forecast',
}
SUFFIX = '\n\nClassify only the single Example 0 above. Return exactly [1] or [0], with no additional text.'

def read(path):
    return json.loads(path.read_text())

def plan_index(path):
    return {(c['method'],c['row_index']):c for c in read(path)['cases']}

old = plan_index(ROOT / 'results/2026-11-09-t2375-explanation-refinement/heldout-plan.json')
new = plan_index(STUDY / 'heldout-plan.json')
audit = [json.loads(line) for line in (RESULT/'audit.jsonl').read_text().splitlines()]
scores = read(RESULT/'comparison.json')['methods']
windows = read(ROOT/'results/2026-11-10-t2375-pre11-coverage/recovered-windows.json')['windows']
groups = {}
errors = Counter()
for r in audit:
    if r['arm'] != 'candidate' or r['prediction'] == r['activating']:
        continue
    assert isinstance(r['prediction'], bool)
    m, i = key = r['method'], r['row_index']
    c = new[key]
    assert r['messages'] == c['candidate_messages']
    def passage(msg):
        assert msg.endswith(SUFFIX)
        return msg[:-len(SUFFIX)].rsplit('Example 0: ',1)[1]
    prefix = passage(old[key]['candidate_messages'][-1]['content'])
    whole = passage(r['messages'][-1]['content'])
    assert whole.startswith(prefix)
    rows = groups.setdefault(c['source_fingerprint'], {})
    rows[m] = dict(row=i, label=r['activating'], prefix=prefix, suffix=whole[len(prefix):], whole=whole)
    errors[m] += 1

def render_prefix(text):
    # Preserve literal benchmark delimiters, including for marked whitespace.
    import re
    return re.sub(r'&lt;&lt;(.*?)&gt;&gt;', r'<mark>&lt;&lt;\1&gt;&gt;</mark>', escape(text), flags=re.S)

def card(fingerprint, rows):
    key = next((m,r['row']) for m,r in rows.items() if (m,r['row']) in TITLES)
    title = TITLES[key]
    preferred = rows.get('fuzz') or rows.get('active_fuzz') or rows['detection']
    assert len({r['suffix'] for r in rows.values()}) == 1
    assert len({r['label'] for r in rows.values()}) == 1
    if 'fuzz' in rows and 'active_fuzz' in rows:
        assert rows['fuzz']['whole'] == rows['active_fuzz']['whole']
    is_miss = preferred['label']
    verdict = 'Expected yes · Judge said no' if is_miss else 'Expected no · Judge said yes'
    badges = ''.join(f'<span>{NAMES[m]} #{r["row"]}</span>' for m,r in rows.items())
    prefix = preferred['prefix']
    # Use the last line of content plus nearby context, retaining trailing marks and newlines.
    start = max(0,len(prefix)-125)
    if start:
        start = prefix.find(' ',start) + 1 or start
        if prefix[:start].rfind('<<') > prefix[:start].rfind('>>'):
            start = prefix[:start].rfind('<<')
    fragment = ('…' if start else '') + prefix[start:]
    w = windows[fingerprint]
    def token_name(t):
        return t.replace(' ', '␠').replace('\n', '↵').replace('\t','⇥')
    firing = ', '.join(escape(token_name(t)) for t,gate in zip(w['str_tokens'],w['activations'],strict=True) if gate>0)
    gate_note = f'<p class="gate-note">Recorded active tokens <code>{firing}</code></p>'
    full = []
    for method in ['detection','fuzz','active_fuzz']:
        if method not in rows or (method=='active_fuzz' and 'fuzz' in rows):
            continue
        label = 'Fuzz and Active Fuzz' if method=='fuzz' and 'active_fuzz' in rows else NAMES[method]
        full.append(f'<h4>{label}</h4><pre>{render_prefix(rows[method]["prefix"])}<span class="suffix">{escape(rows[method]["suffix"])}</span></pre>')
    return (f'<article data-methods="{" ".join(rows)}"><div class="eyeline">{badges}</div>'
            f'<h3>{escape(title)}</h3><p class="verdict">{verdict}</p>'
            f'<p class="excerpt">{render_prefix(fragment)}<span class="suffix">{escape(preferred["suffix"])}</span></p>'
            f'{gate_note}<details><summary>Full evaluated passage</summary>{"".join(full)}</details></article>')

cards = ''.join(card(fingerprint,g) for fingerprint,g in sorted(groups.items(),key=lambda item:min(list(TITLES).index((m,r['row'])) for m,r in item[1].items() if (m,r['row']) in TITLES)))
table = []
judges = []
astra = read(ROOT/'results/2026-12-01-t2375-astra-judge/summary.json')['methods']
for m,name in NAMES.items():
    sc = scores[m]['scores']
    assert errors[m] == 100-sc['candidate_extended']
    table.append(f'<tr><th scope="row">{name}</th>'+''.join(f'<td>{sc[k]}%</td>' for k in ['baseline_prefix','candidate_prefix','baseline_extended','candidate_extended'])+'</tr>')
    result = astra[m]
    qwen, new_judge = result['qwen_correct'], result['astra_correct']
    assert result['n'] == 100 and qwen == sc['candidate_extended']
    delta = new_judge - qwen
    change = f'{delta:+d}' if delta else '0'
    judges.append(f'<tr><th scope="row">{name}</th><td>{qwen}%</td><td>{new_judge}%</td><td>{change} pp</td></tr>')
filters = ''.join(f'<button type="button" data-filter="{m}" aria-pressed="false">{name} · {errors[m]}</button>' for m,name in NAMES.items())
page = (SITE/'template.html').read_text()
for k,v in dict(TABLE=''.join(table),JUDGES=''.join(judges),CARDS=cards,FILTERS=filters,UNIQUE=str(len(groups)),
                DESCRIPTION=escape((STUDY/'candidate-explanation.txt').read_text().strip()),
                ORIGINAL=escape((STUDY/'baseline-explanation.txt').read_text().strip())).items():
    page = page.replace('{{'+k+'}}',v)
out = SITE/'index.html'
out.parent.mkdir(exist_ok=True)
out.write_text(page)
print(dict(errors),len(groups),'distinct passages')
