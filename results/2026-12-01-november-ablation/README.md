# Does Qwen still predict November after ablating L29–T2375?

We used raw Qwen3-4B completions. The outcome is the first next-token distribution at the end of the exact prefix.

| Prefix | Edited token positions (zero-based) | Native top token | Ablated top token | Native P(November) | Ablated P(November) | Change (percentage points) |
|---|---|---|---|---:|---:|---:|
| In the United States, Thanksgiving falls on the fourth Thursday of | 7 ` on`, 8 ` the`, 9 ` fourth` | November | November | 92.945% | 93.705% | +0.760 |
| Americans vote in presidential elections every four years in the month of | 11 ` of` | November | November | 98.389% | 98.568% | +0.179 |

Each intervention subtracts the gated, input-dependent T2375 contribution from the native layer 29 MLP output at the specified positions in a single pass. We preserved every other position in that MLP output. Later layers process the edited residual stream normally. Thanksgiving’s final ` of` had a zero gate and was left native. Election’s earlier ` every` and ` in` remained active.

P(November) sums the single next-token spellings ` November` and ` november`. The top token was taken over the full vocabulary. A zero-strength edit reproduced the entire unhooked next-token logit vector for each prompt. Repeating the ablations reproduced the entire edited vector. The comparison measures each edit on its own sentence. The two prompts and numbers of edited positions differ.

## Reproduction

Stage the [measurement script, two reference cases and launcher](../../experiments/november-ablation-20261201/) in an empty directory. Include the [base model manifest](../../experiments/layer29-ready-20261117/expected-base-verification.json), the [pinned model download script](../../experiments/water-thousand-20261121/fetch_model.py), and the [extracted feature weights](../../experiments/layer29-ready-20261117/reference-L29-T2375.npz) renamed to `L29-T2375.npz`. Run `bash run.sh` with a CUDA GPU and PyTorch 2.7.1 at `/opt/conda/bin/python`. The model uses bfloat16 and eager attention. Gates and contributions are computed in float32, then the edited MLP output is cast back to its native dtype.

[Token traces, intervention sizes, ranks, and top five next tokens](ablation.json) · [Interactive comparison](https://rakaar.github.io/qwen3-molt-exploration/sites/t2375-november-heatmap/#ablation)
