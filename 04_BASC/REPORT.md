# 04_BASC · dev

negative dev, test locked

Full 400-step Overcooked episodes. BC from observed human actions. The barrier
uses loss of partner ingredient and dish work per 100 steps between episode
halves. Report sparse environment reward and signed drift separately. Compact
population and opponent-shaping reimplementations use the same network.

Revision 2. Removed components Inertia.

Values are arithmetic means across training or decoding seeds. See [per-seed metrics](results/metrics_v2.json) and the [development history](results/optimization_log_v2.md).

| Method | Seeds | reward | drift | reward_slow | reward_fast | soups |
|---|---|---:|---:|---:|---:|---:|
| BASC-v2 | 5 | 4.160000 | 0.965000 | 4.206667 | 4.113333 | 0.293333 |
| COLE | 5 | 3.600000 | 0.996667 | 2.653333 | 4.546667 | 0.276667 |
| COLE-Lag | 5 | 4.390000 | 1.026667 | 4.853333 | 3.926667 | 0.333333 |
| FCP | 5 | 4.473333 | 0.981667 | 4.333333 | 4.613333 | 0.333333 |
| FCP-Lag | 5 | 3.743333 | 1.103333 | 3.520000 | 3.966667 | 0.316667 |
| LOLA-DiCE | 5 | 3.826667 | 0.976667 | 2.993333 | 4.660000 | 0.286667 |
| LOLA-DiCE-Lag | 5 | 4.063333 | 1.073333 | 4.066667 | 4.060000 | 0.310000 |
| MEP | 5 | 5.166667 | 1.068333 | 4.646667 | 5.686667 | 0.350000 |
| MEP-Lag | 5 | 4.880000 | 1.060000 | 3.840000 | 5.920000 | 0.286667 |
| No-Barrier | 5 | 5.596667 | 1.013333 | 5.120000 | 6.073333 | 0.320000 |
| No-Implicit | 5 | 3.836667 | 1.061667 | 4.066667 | 3.606667 | 0.310000 |

Failed checks on this split include Barrier.

The test set remains closed. Development results are exploratory and include model selection.

The first row refers to the reduced design. No benefit is claimed for removed components.

On reward, MEP had the best baseline mean of 5.166667. The signed method-minus-baseline difference was -1.006667.

On drift, LOLA-DiCE had the best baseline mean of 0.976667. The signed method-minus-baseline difference was -0.011667.

![Seed estimates](results/plot_main_v2.png)

![Ablations](results/plot_ablation_v2.png)

![Conditions](results/plot_stress_v2.png)
