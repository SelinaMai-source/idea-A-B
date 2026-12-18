# 05_A_DOS · v3

**Development failed, test locked**

The frozen Qwen2.5-VL-7B-Instruct encoder in NF4 sees text summaries of real human-human Overcooked logs and MELD dialogue text. No audio or video was used. MELD events are anger labels. Kitchen events require sustained blocked movement. Train-only windows calibrate temperature on a disjoint final fifth of the training sequence. The filter supplies calibrated probabilities and hidden features to separate linear value heads. Backward induction uses realized payoffs under the learned later stopping rule. No-Wait-Cost removes the training wait penalty. The common evaluation payoff retains it. Myopic has no continuation head.

Utility, autonomy–safety frontier area and empirical gap average the two log sources equally. We vary the intervention charge for the learned policies and thresholds for the controls. The budget is the rate of intervention on event-free windows. The vertical axis measures intervention within one step before or at the first event. The gap uses 256 nested child draws per node on the empirical tree of binary decisions with zero conditional mean increments, following the dual construction in [Becker et al.](https://jmlr.org/beta/papers/v20/18-232.html). This comparison concerns policy-specific finite filtrations and cannot certify optimality under the true stream distribution.

The causal study uses Overcooked-AI 2.0.0, five layouts, both seats and human-log behavior cloning for both players. In a prespecified four-decision window after an observed blockage or a fixed timeout, the robot may substitute one recovery action. The paired control uses the original action and identical uniform random draws. Both episodes last 400 steps. Identical actions and abstentions count as zero gain. Soup gain uses actual delivery events. Autonomy is the retained fraction of partner pot additions and dish pickups, capped at one and aggregated over trials. This is a behavioral proxy. Causal effects apply to the simulation and BC partners only. Premature interventions are descriptive. Strict comparisons use utility, area, gap and mean soup gain.

The displayed seeds are 17.

These observations are exploratory. A single seed cannot estimate training-seed uncertainty. No locked multi-seed test was run.

## Policy comparison

| Method | utility | auc | dual_gap | soup_gain | autonomy |
|---|---:|---:|---:|---:|---:|
| A-DOS-v3 | -0.176458 | 0.297207 | 0.032952 | 0.000000 | 1.000000 |
| No-History | -0.177181 | 0.283665 | 0.039819 | 0.000000 | 1.000000 |
| No-Wait-Cost | -0.188507 | 0.295146 | 0.033408 | 0.000000 | 1.000000 |
| Myopic | -0.177724 | 0.293556 | 0.014518 | 0.000000 | 1.000000 |
| Fixed-Threshold | -0.295090 | 0.230558 | 0.147030 | 0.150000 | 0.968254 |
| Single-Step | -0.213989 | 0.262805 | 0.065120 | 0.000000 | 1.000000 |
| Sliding-GRU | -0.204471 | 0.286431 | 0.029036 | 0.000000 | 1.000000 |
| ReAct-Proactive | -0.260391 | 0.260487 | 0.085404 | 0.250000 | 1.000000 |

## Diagnostics

```json
[
  {
    "temperature": {
      "cook/A-DOS-v3": 0.9605058431625366,
      "cook/No-History": 0.8462526202201843,
      "cook/No-Wait-Cost": 0.9605058431625366,
      "cook/Myopic": 0.9605058431625366,
      "meld/A-DOS-v3": 1.2373712062835693,
      "meld/No-History": 0.9605058431625366,
      "meld/No-Wait-Cost": 1.2373712062835693,
      "meld/Myopic": 1.2373712062835693
    },
    "paired_trials": 20,
    "interventions": {
      "soup_gain": 0.0,
      "autonomy": 1.0,
      "triggered": 0,
      "substitutions": 0,
      "pairs": 20
    }
  }
]
```

## Decision

10 checks failed. inactive recovery or margin, No-History/soup_gain, No-Wait-Cost/soup_gain, Myopic/dual_gap, Myopic/soup_gain, Fixed-Threshold/soup_gain, Single-Step/soup_gain, Sliding-GRU/dual_gap, Sliding-GRU/soup_gain, ReAct-Proactive/soup_gain

[Numerical record](results/metrics_v3.json) · [Development log](results/optimization_log_v3.md) · [Stress tests](results/stress_test_v3.json) · [Ablations](results/ablations_v3.json)

![plot_main_v3.png](results/plot_main_v3.png)

![plot_ablation_v3.png](results/plot_ablation_v3.png)

![plot_pareto_v3.png](results/plot_pareto_v3.png)
