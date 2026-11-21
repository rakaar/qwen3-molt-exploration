# T2375 description scores with the recorded continuation

We scored the original water description and the frozen water-and-eleven description on the entire saved evaluation. Each method has 50 positive cases and 50 negative controls. Each score is the number correct out of 100.

| Method | Original, prefix | Revised, prefix | Original, extended | Revised, extended | Corrected / regressed with revised text, extended |
|---|---:|---:|---:|---:|---:|
| Detection | 79 | 80 | 77 | 90 | 13 / 0 |
| Fuzz | 78 | 80 | 76 | 91 | 15 / 0 |
| Active Fuzz | 78 | 79 | 76 | 90 | 15 / 1 |

## Activations and controls

| Method | Correct activating cases (original → revised) | Correct controls (original → revised) | Previously identified pre-eleven cases (original → revised) | Other activating cases (original → revised) |
|---|---:|---:|---:|---:|
| Detection | 27 → 40 of 50 | 50 → 50 of 50 | 0 → 10 of 12 | 27 → 30 of 38 |
| Fuzz | 26 → 41 of 50 | 50 → 50 of 50 | 0 → 11 of 12 | 26 → 30 of 38 |
| Active Fuzz | 26 → 41 of 50 | 50 → 49 of 50 | 0 → 11 of 12 | 26 → 30 of 38 |

## How to read the comparison

Detection asks whether a passage activates the transform. Fuzz asks whether the marked positions fit the explanation. Active Fuzz also uses positive passages for its controls, marking inactive positions. Fuzz and Active Fuzz share their 50 positive prompts.

Each extended prompt preserves the original label, highlights and few-shot examples. We appended up to 16 recorded subject-model tokens as unhighlighted context for the judge. Of 100 unique passages, 98 had 16 following tokens, one had 14 and one ended at the evaluation window. All cases stayed in the denominator. This measures whether the description helps a judge recognize recorded activations with hindsight.

The original evaluation split conversations with a fixed seed and sampled activating windows across the range of conversation-peak gate strengths. These are the same benchmark cases used in the earlier prefix-only runs. They are not a new uniform random draw of firing token positions. No description was revised during this comparison.

The extended scores come from 600 new decisions with the same verified local Qwen3.8-27B-NVFP4 judge and inference settings as the earlier prefix-only runs. The original historical dashboard endpoint has no independently verified weight identity. 0 responses failed parsing. Predictions agreed with the earlier targeted lookahead run for 96/96 overlapping requests.

[Case-level paired scores](paired-scores.csv) · [Protocol](../../experiments/t2375-full-lookahead-20261122/protocol.json) · [Prior description and cutoff study](https://rakaar.github.io/qwen3-molt-exploration/results/2026-11-10-t2375-evaluation-cutoff/) · [Classifier source](https://github.com/agents-for-interp/agentic-delphi/tree/87f934d1b3728b1b6c038398a35287e0e24e4ad7/delphi/scorers/classifier)
