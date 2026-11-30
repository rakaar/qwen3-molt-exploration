"""Remove L29–T2375 at prespecified prompt positions and score the next token."""
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

root = Path(__file__).resolve().parent
def read(path):
    return json.loads((root / path).read_text())

assert read("model-verified.json")["revision"] == "1cfa9a7208912126459214e8b04321603b3df60c"
feature_sha = hashlib.sha256((root / "L29-T2375.npz").read_bytes()).hexdigest()
assert feature_sha == "8ae225a36fcfd920adf9cd06aacfbcc53011343b0fbb4e8880cc7ff97111e57c"
torch.backends.cuda.matmul.allow_tf32 = False
with np.load(root / "L29-T2375.npz") as archive:
    w = {k: torch.tensor(archive[k], device="cuda").float() for k in archive.files}
model = AutoModelForCausalLM.from_pretrained(root / "model", local_files_only=True,
    dtype=torch.bfloat16, attn_implementation="eager").eval().cuda()
tok = AutoTokenizer.from_pretrained(root / "model", local_files_only=True)
layer = model.model.layers[29]
targets = {"thanksgiving": ([7, 8, 9], [" on", " the", " fourth"]), "election": ([11], [" of"])}
nov_ids = [tok.encode(s, add_special_tokens=False) for s in [" November", " november"]]
assert nov_ids == [[6702], [84223]]
nov_ids = [x[0] for x in nov_ids]

def summarize(logits):
    prob = logits.softmax(-1)
    def item(i):
        return dict(id=i, token=tok.decode([i]), probability=prob[i].item(),
                    rank=int((logits > logits[i]).sum().item())+1)
    return dict(p_november=prob[nov_ids].double().sum().item(),
                november_tokens=[item(i) for i in nov_ids],
                top5=[item(i) for i in logits.topk(5).indices.tolist()])

@torch.inference_mode()
def run_case(row):
    ids = tok.encode(row["text"], add_special_tokens=False)
    assert ids == [t["id"] for t in row["tokens"]]
    positions, expected = targets[row["id"]]
    assert [tok.decode([ids[p]]) for p in positions] == expected
    inputs = torch.tensor([ids], device="cuda")
    def predict():
        return model(inputs, use_cache=False, logits_to_keep=1).logits[0,-1].float()
    bare = predict()
    def measure(off):
        captured = {}
        def observe(_module, args):
            assert not captured
            z = (args[0][0].float() - w["input_mean"]) / w["input_std"]
            raw = z @ w["e"] + w["bias"]
            gate = torch.where((raw > w["theta"]) & (raw > 0), raw, 0.)
            captured["gates"] = gate.tolist()
            assert [x>0 for x in captured["gates"]] == [t["gate"]>0 for t in row["tokens"]]
            operator = ((z[positions] @ w["V"]) @ w["U"]) * w["output_std"]
            captured["contribution"] = gate[positions,None] * operator
        def edit(_module, _args, output):
            delta = captured["contribution"]
            assert (delta.norm(dim=-1)>0).all()
            changed = output.clone()
            source = output[0,positions].float()
            changed[0,positions] = (source - (delta if off else torch.zeros_like(delta))).to(output.dtype)
            diff = changed[0].float() - output[0].float()
            altered = diff.ne(0).any(dim=-1).nonzero().flatten().tolist()
            assert altered == (positions if off else [])
            captured["applied"] = diff[positions].norm(dim=-1).tolist()
            return changed
        with ExitStack() as hooks:
            hooks.enter_context(layer.post_attention_layernorm.register_forward_pre_hook(observe))
            hooks.enter_context(layer.mlp.register_forward_hook(edit))
            logits = predict()
        return logits,captured
    sham, baseline = measure(False)
    edited, cap = measure(True)
    replay, _ = measure(True)
    assert torch.equal(bare, sham) and torch.equal(edited, replay) and torch.equal(bare, predict())
    assert baseline["gates"] == cap["gates"]
    native, off = summarize(bare), summarize(edited)
    return dict(id=row["id"], prompt=row["text"], native=native, ablated=off,
        delta_november_pp=100*(off["p_november"]-native["p_november"]),
        native_token_trace=[dict(position=i,token=tok.decode([idx]),gate=g,edited=i in positions)
            for i,(idx,g) in enumerate(zip(ids,cap["gates"]))],
        sites=[dict(position=p,token=expected[k],gate=cap["gates"][p],
                    contribution_l2=cap["contribution"][k].norm().item(),
                    applied_delta_l2=cap["applied"][k]) for k,p in enumerate(positions)],
        unchanged_other_mlp_positions=True,sham_matches_native_all_logits=True,
        repeat_matches_ablated_all_logits=True,unhooked_replay_matches_native_all_logits=True)

cases = [run_case(row) for row in read("native-reference.json") if row["id"] in targets]
assert [r["id"] for r in cases] == list(targets)
report = dict(model="Qwen/Qwen3-4B",revision=read("model-verified.json")["revision"],feature_sha256=feature_sha,
              layer=29,transform=2375,gate_threshold=w["theta"].item(),dtype="bfloat16",
              torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),
              cases=cases)
(root/"ablation.json").write_text(json.dumps(report,indent=2)+"\n")
for case in cases:
    print(case["id"],case["native"]["p_november"],case["ablated"]["p_november"],case["ablated"]["top5"][0],flush=True)
