# Adaptive Reset Curriculum

Official MiniGrid and Overcooked-AI use disjoint authored layouts for fitting, feedback and transfer. The inner policy learns from simulator trajectories. An outer selector updates expected progress and reset sensitivity after measuring independent validation improvement. The denominator includes observed reset count, task switches and interaction steps in normalized units. It is an experimental resource proxy. PAIRED uses a matched antagonist and a discrete task proposer. PLR prioritizes high learning error. The fixed proposer uses Qwen once.

## Comparison

Controls include Uniform Random, PAIRED, PLR, Fixed-LLM Task Proposer. Component checks include No-Reset-Cost, Fixed-Phi. The development decision uses gain_per_budget. The [configuration](config.yaml) fixes all three development settings.

The queue enters this study only after all earlier verified pushes. Run `bash run_v4.sh status` at the repository root for progress. Local episodes and checkpoints remain outside Git. A signed-off result requires the generated report, metrics and paired comparisons. The implementation uses matched adaptations of published control ideas. It does not claim reproduction of their published scores.
