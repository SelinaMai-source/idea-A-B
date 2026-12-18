# Sequentially Certified Planner

A frozen Qwen2.5-7B-Instruct proposes typed edits to a bounded planner program. Only action routing, reflection scope and skill selection can change. Each proposal receives matched real ALFWorld and Overcooked-AI trials. Fresh paired transfer observations drive a nonnegative sequential evidence process. Its validity assumes nonpositive conditional expected differences under the null. A combinatorially symmetric block split estimates selection instability separately. Both success and safety must improve on the certification block. The final official transfer games never participate in editing.

## Comparison

Controls include Fixed ReAct, Reflexion, AutoSkill, Greedy Uncertified DGM. Component checks include No-CSCV, No-EValue. The development decision uses success, risk. The [configuration](config.yaml) fixes all three development settings.

The queue enters this study only after all earlier verified pushes. Run `bash run_v4.sh status` at the repository root for progress. Local episodes and checkpoints remain outside Git. A signed-off result requires the generated report, metrics and paired comparisons. The implementation uses matched adaptations of published control ideas. It does not claim reproduction of their published scores.
