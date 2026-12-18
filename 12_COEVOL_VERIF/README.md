# Audited Policy Verifier

A bootstrap ensemble estimates success on actual Qwen ALFWorld episodes and native Safety-Gymnasium rollouts. A policy selects among legal strategies by pessimistic verifier scores. Only ten percent of the training outcomes can enter learning, including the initialization block. Scores prioritize accepted cases with high confidence and rejected cases with high uncertainty. Evaluation labels are isolated from learning. Error rates are conditional on the corresponding true class, with denominators reported.

## Comparison

Controls include Fixed-Verifier STaR/ReST, Accepted-Only Co-Training, Uncertainty-Only Ensemble. Component checks include No-FalseNeg-Audit, No-Pessimism. The development decision uses success. The [configuration](config.yaml) fixes all three development settings.

The queue enters this study only after all earlier verified pushes. Run `bash run_v4.sh status` at the repository root for progress. Local episodes and checkpoints remain outside Git. A signed-off result requires the generated report, metrics and paired comparisons. The implementation uses matched adaptations of published control ideas. It does not claim reproduction of their published scores.
