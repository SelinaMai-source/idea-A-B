# 05_A_DOS · dev

negative single-seed smoke, test locked

A-DOS on real logs. The intervention target is the next logged deadlock
or MELD anger label. Utilities describe timing, not a causal effect of help.
Nested draws resample real suffixes conditional on observed decision prefixes.
The dual bounds the finite empirical process with this filtration only.

Revision 2. Removed components none.

Values are arithmetic means across training or decoding seeds. See [per-seed metrics](results/metrics_v2.json) and the [development history](results/optimization_log_v2.md).

| Method | Seeds | utility | premature | auc | dual_gap |
|---|---|---:|---:|---:|---:|
| A-DOS-v2 | 1 | -0.162663 | 0.072289 | 0.322764 | 0.015602 |
| Fixed-Threshold | 1 | -0.295090 | 0.538199 | 0.239980 | 0.146951 |
| Myopic | 1 | -0.180736 | 0.024096 | 0.306262 | 0.017349 |
| No-History | 1 | -0.188567 | 0.120482 | 0.317531 | 0.039699 |
| No-Wait-Cost | 1 | -0.189772 | 0.042169 | 0.335870 | 0.023373 |
| ReAct-Proactive | 1 | -0.260391 | 0.209789 | 0.260487 | 0.085404 |
| Single-Step | 1 | -0.228567 | 0.168675 | 0.266270 | 0.053133 |
| Sliding-GRU | 1 | -0.195796 | 0.054217 | 0.293550 | 0.029398 |

Failed checks on this split include History, Wait-Cost, Lookahead.

The test set remains closed. Development results are exploratory and include model selection.

On utility, Sliding-GRU had the best baseline mean of -0.195796. The signed method-minus-baseline difference was +0.033133.

On premature, Sliding-GRU had the best baseline mean of 0.054217. The signed method-minus-baseline difference was +0.018072.

![Seed estimates](results/plot_main_v2.png)

![Ablations](results/plot_ablation_v2.png)

![Conditions](results/plot_stress_v2.png)
