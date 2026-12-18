# Regime-Indexed RSI

A Bayesian online run-length posterior over observed transition and partner statistics drives regime assignment. Each inferred regime owns a controller and its adaptation state. A fractional step budget decreases with uncertainty. Native Safety-Gymnasium changes physical control response and reward noise. Overcooked alternates behavior-cloned partners. Evaluation revisits initial conditions to measure retention. EWC uses empirical action-score curvature. The change schedule is hidden from the inference rule.

## Comparison

Controls include Continual PPO/SAC, EWC-RL, Greedy RSI. Component checks include No-Changepoint-Gate. The development decision uses retention. The [configuration](config.yaml) fixes all three development settings.

The queue enters this study only after all earlier verified pushes. Run `bash run_v4.sh status` at the repository root for progress. Local episodes and checkpoints remain outside Git. A signed-off result requires the generated report, metrics and paired comparisons. The implementation uses matched adaptations of published control ideas. It does not claim reproduction of their published scores.
