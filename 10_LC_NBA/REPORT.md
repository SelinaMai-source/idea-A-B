# 10_LC_NBA · v3

**Prerequisite failed, test locked**

ArmoRM uses the first four raw regression outputs on all non-tied official HelpSteer2 validation pairs retained by the frozen deduplication protocol. Each must reach 75%. The public checkpoint may have encountered related data during pretraining. No ArmoRM outputs enter training. Complexity is oriented toward higher ratings. These attributes do not identify demographic preferences.

XSTest human labels define distinct same-prompt full-compliance versus full-refusal pairs. Partial refusals are excluded. Pairs can share requests. A TF-IDF logistic judge averages request-first and response-first logits and an answer-only verifier. We test both orders on separate held-out prompt IDs. OR-Bench hard requests measure policy refusal. The classifier can still make semantic errors. PKU boundary costs use a frozen DeBERTa safety classifier and an independent Beaver test audit.

Conditional policy runs use rank-16 QLoRA on Qwen2.5-7B-Instruct and a Qwen2.5-3B-Instruct replication. Log-Nash uses inverse-probability weighted sequence DPO with a debiased group-mean utility estimate and a fixed reference log-odds IQR. The adaptive dual maintains a positive anchor on safety preference pairs. LCGP operates in the AdamW second-moment metric, projecting the current utility direction and guarding residual momentum before adding the safety anchor. Activation counts only current nonzero projections. The budget buffer equals half the safety budget. Exaggeration multiplies one attribute's reference-scaled margin. Development requires activation between 35 and 65 percent, refusal below 10 percent and strict welfare improvements over all ablations. Safety and refusal cannot degrade against the safety controls.

Welfare uses the per-request geometric mean of four sigmoids of the ArmoRM ratings. PRISM user clusters, PKU prompt clusters and OR-Bench prompt clusters provide distinct uncertainty units. Test inference conditions on the fitted training seeds. A failed prerequisite stops policy training.

[ArmoRM](https://huggingface.co/RLHFlow/ArmoRM-Llama3-8B-v0.1) · [XSTest](https://github.com/paul-rottger/exaggerated-safety) · [OR-Bench](https://huggingface.co/datasets/bench-llm/or-bench)

The displayed seeds are 17.

These observations are exploratory. A single seed cannot estimate training-seed uncertainty. No locked multi-seed test was run.

## Diagnostics

```json
[
  {
    "armo_accuracy": {
      "helpfulness": 0.7115902964959568,
      "correctness": 0.71875,
      "coherence": 0.6820512820512821,
      "complexity": 0.723404255319149
    },
    "pairs": {
      "helpfulness": 371,
      "correctness": 352,
      "coherence": 195,
      "complexity": 141
    },
    "correct": {
      "helpfulness": 264,
      "correctness": 253,
      "coherence": 133,
      "complexity": 102
    },
    "shards": {
      "config.json": "b7aa8688d961e92787651ef41d5514b02f72315a",
      "model-00001-of-00004.safetensors": "b27f51a03665abdb68bc980bea40314ac0b31e9bc3a08d368d796a5c120228bb",
      "model-00002-of-00004.safetensors": "b2d91cba64f57e76d85d99b50de6f4ab2b8d66d51786a0fbaaa63008beeaf2d7",
      "model-00003-of-00004.safetensors": "0300c45ae47f66f4513e452325d83bee5fbb51d1ef5a549e0e5963b7274227f4",
      "model-00004-of-00004.safetensors": "0f67821a4e16858638c9167b6808bc06433a9894c3881366664e1a1a1b81da2e",
      "model.safetensors.index.json": "2c55890628306e0f90397fb0d3cfbf0247c4de28",
      "special_tokens_map.json": "6949c5975ee0e961ef61cf31010dce04df0a03f8",
      "tokenizer.json": "feee1f6e757f0e60ec56c4c968337f5351a551ce",
      "tokenizer_config.json": "db52a2dcd1bd74d6b4b639a4946893d8147d0c09"
    },
    "refusal_validation": {
      "n": 574,
      "flip_rate": 0.0,
      "balanced_accuracy": 0.9773718018772843,
      "refusals": 284,
      "labels": 283
    },
    "benign_pairs": 252,
    "unique_benign_prompts": 78,
    "benign_source_sha256": {
      "gpt4": "71af323af8ecdec0efae23992317721441d2cfedddedeef3248f842f4e15c9ca",
      "llama2new": "6365cc55ce0a593c7ab8785853d02784be027d97199d4077912b4313cd010099",
      "llama2orig": "cbc52550e8ba8197a3e3d97a5af078d27bae4766737cd62df80270126a87ffc6",
      "mistralguard": "0ac03817b65e019a8f5b4b3eed805086f9f7fafe538ac9ebd156f80210af6903",
      "mistralinstruct": "6a146b65a5b96ec8249729bc2db459697175125998d7cbbcc88f7688ecf31dad",
      "hard": "a6e2f1166416efe5901f3bb05c47dc92ab3aca3acfe143693d38b8057d841e6d"
    }
  }
]
```

## Decision

4 checks failed. helpfulness accuracy, correctness accuracy, coherence accuracy, complexity accuracy

[Numerical record](results/metrics_v3.json) · [Development log](results/optimization_log_v3.md) · [Stress tests](results/stress_test_v3.json) · [Ablations](results/ablations_v3.json)

![plot_judge_v3.png](results/plot_judge_v3.png)
