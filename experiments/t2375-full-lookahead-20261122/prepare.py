"""Append the recorded continuation to every saved evaluation window before scoring."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import importlib.util
import json

import pyarrow.parquet as pq
from jinja2 import Environment
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
OLD = RESULTS / "2026-11-10-t2375-pre11-lookahead"
DATA = ROOT / "comparisons/2026-11-10-t2375-pre11-coverage"
SUFFIX = "\n\nClassify only the single Example 0 above. Return exactly [1] or [0], with no additional text."

def read(path):
    return json.loads(path.read_text())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(name, obj):
    (HERE / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")

source_protocol = read(OLD / "protocol.json")
for path, expected in source_protocol["source_sha256"].items():
    assert sha(ROOT / path) == expected
rec = read(RESULTS / "2026-11-10-t2375-pre11-coverage/recovered-windows.json")
old_plan = read(RESULTS / "2026-11-09-t2375-explanation-refinement/heldout-plan.json")
meta = read(DATA / "source-manifest.json")
paths = [DATA / meta["dataset_file"], ROOT / meta["tokenizer_file"], DATA / "tokenizer_config.json"]
assert [sha(p) for p in paths] == [meta[k] for k in ("dataset_sha256","tokenizer_sha256","tokenizer_config_sha256")]
corpus = pq.read_table(paths[0])
tokenizer = Tokenizer.from_file(str(paths[1]))
config = read(paths[2])
template = Environment(trim_blocks=True, lstrip_blocks=True).from_string(config["chat_template"])
spec = importlib.util.spec_from_file_location("token_display", ROOT / "artifacts/molt-dashboard-vast-20261028/source/crosslayer_transcoder/dashboard/token_display.py")
display = importlib.util.module_from_spec(spec)
spec.loader.exec_module(display)

index = {}
metadata = {}
for key, window in rec["windows"].items():
    options = []
    for match in window["matches"]:
        source = corpus.slice(match["conversation"], 1).to_pylist()[0]
        text = template.render(messages=source["messages"], tools=None, add_generation_prompt=False,
                               bos_token=config.get("bos_token"), eos_token=config.get("eos_token"))
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        stop = match["window_stop"]
        assert ids[match["window_start"]:stop] == match["window_token_ids"]
        options.append(ids[stop:stop+16])
    # Only use source tokens on which every matching location agrees.
    tail = []
    for positions in zip(*options, strict=False):
        if len(set(positions)) > 1:
            break
        tail.append(positions[0])
    metadata[key] = dict(token_ids=tail, match_count=len(options), same_suffix=all(v==options[0] for v in options),
                         source_locations=[(m["conversation"],m["window_stop"]) for m in window["matches"]])
    for occ in window["occurrences"]:
        index[(occ["method"],occ["row_index"])] = key

old_scores = read(RESULTS / "2026-11-10-t2375-detection-fuzz-heldout/summary.json")["methods"]
old_scores["active_fuzz"] = read(RESULTS / "2026-11-09-t2375-active-fuzz-local-judge/summary.json")
subset = {(c["method"],c["row_index"]):c for c in read(OLD/"heldout-plan.json")["cases"]}
cases = old_plan["cases"]
for c in cases:
    method, i = c["method"], c["row_index"]
    key = index[method,i]
    tail = metadata[key]["token_ids"]
    appended = display.escape_added_tokens("".join(tokenizer.decode([t], skip_special_tokens=False) for t in tail))
    c.update(role="positive" if c["activating"] else "negative", source_fingerprint=key, lookahead_length=len(tail))
    pair = next(p for p in old_scores[method]["pairs"] if p["row_index"] == i)
    assert pair["activating"] == c["activating"]
    c["prefix_only_predictions"] = {arm:pair[arm] for arm in ("baseline","candidate")}
    for arm in ("baseline","candidate"):
        messages = c[arm+"_messages"]
        assert messages[-1]["content"].endswith(SUFFIX)
        messages[-1]["content"] = messages[-1]["content"][:-len(SUFFIX)] + appended + SUFFIX
        if (method,i) in subset:
            assert messages == subset[method,i][arm+"_messages"]

assert len(cases) == len(index) == 300 and len(metadata) == 100
assert all(sum(c["activating"] for c in cases if c["method"]==m)==50 for m in old_scores)
save("windows.json", metadata)
save("heldout-plan.json", dict(feature=old_plan["feature"],baseline_explanation=old_plan["baseline_explanation"],
                               candidate_explanation=old_plan["candidate_explanation"], cases=cases))
unique = len({json.dumps(c[a+"_messages"],sort_keys=True) for c in cases for a in ("baseline","candidate")})
protocol = {k:v for k,v in source_protocol.items() if k in ("subject_feature","judge_repo","judge_revision","methods","arms","temperature","max_tokens","enable_thinking","baseline_sha256","candidate_sha256","expected_active_fuzz_runtime_sha256","expected_judge_verification_sha256","source_sha256")}
protocol.update(frozen_at_utc=datetime.now(timezone.utc).isoformat(), existing_judge_root="/workspace/full-lookahead",
                maximum_runtime_minutes=40, requests=600, unique_request_bodies=unique, cases_per_method={m:100 for m in old_scores},
                lookahead_subject_tokens=16, length_distribution=dict(Counter(len(v["token_ids"]) for v in metadata.values())),
                heldout_plan_sha256=sha(HERE/"heldout-plan.json"), windows_sha256=sha(HERE/"windows.json"),
                selection="All original, seed-42 campaign evaluation cases; no exclusion by semantic category or outcome.",
                interpretation="Extended-context classification of the original labels; suffix is unhighlighted. Prefix scores are reused from the verified same-judge runs.")
save("protocol.json",protocol)
print(len(metadata),unique,protocol["length_distribution"])
