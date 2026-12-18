# Bounded Skill Consolidation

Qwen2.5-7B-Instruct derives skills from real interactive ALFWorld episodes over at least fifty rounds. Held-out probes estimate utility, correlated failure, encoded length and synchronized inference latency. The selector enforces context and measured latency limits while retaining complementary skills. A budget bounds admission using measured probe times. Realized latency is reported separately. Evaluation uses the same task families and prompt limits for each policy.

## Comparison

Controls include No-Skill ReAct, Voyager Append-Only, Reflexion, AutoSkill. Component checks include No-Correlation-Penalty, No-Latency-Budget. The development decision uses success. The [configuration](config.yaml) fixes all three development settings.

The queue enters this study only after all earlier verified pushes. Run `bash run_v4.sh status` at the repository root for progress. Local episodes and checkpoints remain outside Git. A signed-off result requires the generated report, metrics and paired comparisons. The implementation uses matched adaptations of published control ideas. It does not claim reproduction of their published scores.
