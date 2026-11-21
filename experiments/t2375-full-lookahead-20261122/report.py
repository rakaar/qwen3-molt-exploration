"""Verify case-level predictions and summarize the description-by-context comparison."""
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "2026-11-22-t2375-full-lookahead"

def load(path):
    return json.loads(path.read_text())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

protocol = load(HERE/"protocol.json")
plan = load(HERE/"heldout-plan.json")
summary = load(OUT/"summary.json")
assert sha(HERE/"heldout-plan.json") == protocol["heldout_plan_sha256"]
assert sha(HERE/"run.py") == summary["runtime"]["source_sha256"]["run.py"]
assert summary["protocol"] == protocol and summary["requests"] == 600
for item in load(OUT/"transfer-manifest.json")["files"]:
    file = OUT/item["path"]
    assert sha(file) == item["sha256"] and file.stat().st_size == item["bytes"]
for name in ("baseline","candidate"):
    text=(HERE/(name+"-explanation.txt")).read_text().strip()
    assert text == plan[name+"_explanation"]
    assert hashlib.sha256(text.encode()).hexdigest()==protocol[name+"_sha256"]
assert load(OUT/"judge-settings-comparison.json")["all_match"]
audit = [json.loads(line) for line in (OUT/"audit.jsonl").read_text().splitlines()]
assert len(audit)==600
by_key = {(r["method"],r["row_index"],r["arm"]):r for r in audit}
assert len(by_key)==600
pilot = RESULTS/"2026-11-10-t2375-pre11-lookahead"
pilot_requests = {r["request_sha256"]:r["prediction"] for r in map(json.loads,(pilot/"audit.jsonl").read_text().splitlines())}
pilot_rows = {(r["method"],r["row_index"]) for r in load(pilot/"heldout-plan.json")["cases"]}
old_prefix = load(RESULTS/"2026-11-10-t2375-detection-fuzz-heldout/summary.json")["methods"]
old_prefix["active_fuzz"] = load(RESULTS/"2026-11-09-t2375-active-fuzz-local-judge/summary.json")
windows = load(HERE/"windows.json")
results = []
matches = 0
total_shared = 0
for c in plan["cases"]:
    method, i = c["method"], c["row_index"]
    old = next(v for v in old_prefix[method]["pairs"] if v["row_index"]==i)
    assert old["activating"]==c["activating"]
    r = dict(method=method,row_index=i,window=c["source_fingerprint"],activating=c["activating"],
             pilot=(method,i) in pilot_rows,lookahead_tokens=c["lookahead_length"])
    for arm in ("baseline","candidate"):
        response=by_key[method,i,arm]
        assert response["activating"]==r["activating"] and response["messages"]==c[arm+"_messages"]
        assert len(response["prompt_token_ids"])+32 <= 4096
        parsed = {"[0]":False,"[1]":True}.get(response["response"].strip()) if response["finish_reason"]=="stop" else None
        assert response["prediction"] is parsed
        r[arm+"_prefix"]=old[arm]
        r[arm+"_extended"]=parsed
        if r["pilot"]:
            total_shared += 1
            matches += pilot_requests[response["request_sha256"]] == parsed
    results.append(r)
with (OUT/"paired-scores.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
lines=["# T2375 description scores with the recorded continuation","",
       "We scored the original water description and the frozen water-and-eleven description on the entire saved evaluation. Each method has 50 positive cases and 50 negative controls. Each score is the number correct out of 100.",
       "", "| Method | Original, prefix | Revised, prefix | Original, extended | Revised, extended | Corrected / regressed with revised text, extended |",
       "|---|---:|---:|---:|---:|---:|"]
groups={}
names={"detection":"Detection","fuzz":"Fuzz","active_fuzz":"Active Fuzz"}
arms=("baseline_prefix","candidate_prefix","baseline_extended","candidate_extended")
for method in protocol["methods"]:
    rows=[r for r in results if r["method"]==method]
    scores={a:sum(r[a]==r["activating"] for r in rows) for a in arms}
    def counts(sub):
        return {"size":len(sub),"original_correct":sum(r["baseline_extended"]==r["activating"] for r in sub),
                "revised_correct":sum(r["candidate_extended"]==r["activating"] for r in sub),
                "corrected":sum(r["baseline_extended"]!=r["activating"]==r["candidate_extended"] for r in sub),
                "regressed":sum(r["baseline_extended"]==r["activating"]!=r["candidate_extended"] for r in sub)}
    groups[method]=dict(scores=scores,all=counts(rows),positive=counts([r for r in rows if r["activating"]]),
                        negative=counts([r for r in rows if not r["activating"]]),
                        known_pre11_positive=counts([r for r in rows if r["activating"] and r["pilot"]]),
                        other_positive=counts([r for r in rows if r["activating"] and not r["pilot"]]))
    g=groups[method]["all"]
    lines.append(f'| {names[method]} | '+ ' | '.join(str(scores[a]) for a in arms) + f' | {g["corrected"]} / {g["regressed"]} |')
lines += ["","## Activations and controls","",
          "| Method | Correct activating cases (original → revised) | Correct controls (original → revised) | Previously identified pre-eleven cases (original → revised) | Other activating cases (original → revised) |",
          "|---|---:|---:|---:|---:|"]
for m,g in groups.items():
    lines.append("| "+names[m]+" | "+" | ".join(f'{g[k]["original_correct"]} → {g[k]["revised_correct"]} of {g[k]["size"]}' for k in ("positive","negative","known_pre11_positive","other_positive"))+" |")
invalid=sum(r["prediction"] is None for r in audit)
lines+=["","## How to read the comparison","",
        "Detection asks whether a passage activates the transform. Fuzz asks whether the marked positions fit the explanation. Active Fuzz also uses positive passages for its controls, marking inactive positions. Fuzz and Active Fuzz share their 50 positive prompts.",
        "", "Each extended prompt preserves the original label, highlights and few-shot examples. We appended up to 16 recorded subject-model tokens as unhighlighted context for the judge. Of 100 unique passages, 98 had 16 following tokens, one had 14 and one ended at the evaluation window. All cases stayed in the denominator. This measures whether the description helps a judge recognize recorded activations with hindsight.",
        "", "The original evaluation split conversations with a fixed seed and sampled activating windows across the range of conversation-peak gate strengths. These are the same benchmark cases used in the earlier prefix-only runs. They are not a new uniform random draw of firing token positions. No description was revised during this comparison.",
        "", f"The extended scores come from 600 new decisions with the same verified local Qwen3.8-27B-NVFP4 judge and inference settings as the earlier prefix-only runs. The original historical dashboard endpoint has no independently verified weight identity. {invalid} responses failed parsing. Predictions agreed with the earlier targeted lookahead run for {matches}/{total_shared} overlapping requests.",
        "", "[Case-level paired scores](paired-scores.csv) · [Protocol](../../experiments/t2375-full-lookahead-20261122/protocol.json) · [Prior description and cutoff study](https://rakaar.github.io/qwen3-molt-exploration/results/2026-11-10-t2375-evaluation-cutoff/) · [Classifier source](https://github.com/agents-for-interp/agentic-delphi/tree/87f934d1b3728b1b6c038398a35287e0e24e4ad7/delphi/scorers/classifier)"]
(OUT/"README.md").write_text("\n".join(lines)+"\n")
(OUT/"comparison.json").write_text(json.dumps(dict(methods=groups,overlap_agreement=matches,overlap_total=total_shared,invalid=invalid),indent=2)+"\n")
print("\n".join(lines[:10]))
