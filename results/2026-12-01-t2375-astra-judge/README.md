# L29–T2375 judge comparison

The two judges classified the same 100 held-out rows per method with the revised water-and-eleven description and up to 16 recorded continuation tokens. Each method has 50 positive and 50 negative labels. Detection scores the passage as a whole. Fuzz and Active Fuzz score the marked tokens.

The Qwen decisions come from the [archived extended-input run](../2026-11-22-t2375-full-lookahead/README.md). That run used `vrfai/Qwen3.8-27B-NVFP4` at temperature zero with thinking disabled. The Astra run used `gpt-6.2-astra` at medium reasoning effort through Codex CLI 0.172.0. Each distinct prompt ran in a fresh ephemeral conversation. The archived system text supplied the base instructions, the three demonstration exchanges retained their user and assistant roles, and the original final user message supplied the test case. Astra received neither the case label nor Qwen’s decision. The two judges used their respective inference runtimes.

The [predictions](predictions.jsonl) contain one binary response per distinct prompt, identified by a SHA-256 hash of the archived message list. The [paired scores](paired-scores.csv) match those 250 responses to all 300 rows, including the 50 positive prompts shared by Fuzz and Active Fuzz. The [summary](summary.json) counts correct classifications and both directions of disagreement for each method.

The [scoring script](../../experiments/t2375-astra-judge-20261201/run.py) resumes from saved predictions. The [report script](../../experiments/t2375-astra-judge-20261201/report.py) verifies the prompts against the held-out plan and checks the paired Qwen totals against the earlier publication.
