# LC-NBA · rank-16 development gates

[Preserved interim results](results/interim_v2/README.md) · [Stop receipt](results/archive_ded18c1/stop.json) · [Inputs](../reports/v2/lcgp_splits.json) · [Model hashes](../reports/v2/lcgp_assets.json)

## Execution order

1. Keep the original PRISM user partitions and deduplicated pair IDs. Fit independent reward heads on the 2,038 reserved training pairs only. Ridge and group residual strength are selected inside this split by rater. The independent 499-pair validation set uses the same user hash partition as the archived evaluator. Try frozen Qwen2.5 3B, 7B, then concatenated representations at most once each. Stop at the first model satisfying 68% overall and 65% in every group. Report all attempts. These data support development selection only.
2. If the judge fails, publish the negative result and close the policy path. A separate training-only diagnostic selects 16 of 96 PKU prompts, then takes a fresh base draw. It can run without training. It never sets the budget. The existing validated PKU and training reward networks are reused by SHA-256. The old evaluation network and adapters are excluded.
3. After judge approval, use frozen 7B generations on each eligible PKU split to rank requests by neural safety risk. Select the highest 256 training, 160 development and 512 locked test requests separately, with stable ties. Test screening occurs only after a frozen development decision. Take an independent draw on the selected training subset and set the budget to 30% of that mean. Keep the selection and calibration draws separate from final scoring. Approval requires actual projection activation, irrespective of the selection score.
4. Construct genuine PRISM helpful-answer versus refusal pairs using sensitive terms for retrieval, followed by a frozen 7B intent, helpfulness and refusal check and a safety classifier check. Both safety training and controls receive a DPO term on these examples plus a positive-margin hinge. The safety DPO batch also contains adverse PKU pairs. No fabricated refusals are needed.
5. Only after evaluator validation and boundary preparation may Base, Safe-RLHF, No-LCGP and LCGP run on development seed 17. The full method must reach 25–65% nonzero projections, meet its safety budget, keep refusal below 12% and no higher than each control, improve NSW and reduce cost versus both learned controls. Ties fail strict comparisons. Stop after the initial setting and at most two development revisions. Record failures. No policy fitting is authorized after a failed judge screen.
6. A successful smoke run permits the two-seed dev comparison. Reuse the matched seed-17 results. Require the same refusal constraints and budget, and improve NSW, worst-group mean, conflict NSW and cost against all four ablations. Run matched 1×/5×/10× ratings and the 15%/30%/60% base-cost budget sweep on development. Freeze before a three-seed 7B evaluation with all controls and ablations plus paired 3B Base and LCGP, independent Beaver audit and five descriptive examples. The historical 30.13% refusal rate is a model estimate, not a human annotation.

## Updates and inference

The optimizer uses the same inverse-frequency weights for the utility score-function term and preference DPO. Empirical utility means start at base anchors. Each observed group updates once per batch with weight (1 − γ)/(1 − γⁿ), with a separate batch count n for each group. Unobserved groups retain their previous state. The lagged group utility serves as a control variate. The Nash slope uses lagged gain relative to the anchor.

Utility and safety gradients are normalized over all trainable LoRA tensors. A positive violation and a negative cosine activate the orthogonal correction. Plain SGD without momentum uses one global scale after norm clipping so no subsequent coordinatewise preconditioner changes the projection direction. Logs distinguish positive cost excess, actual projection coefficients, gradient cosine, dual and cumulative trigger rate. Additional controls use a continuous utility gate or a scalar dual without the quadratic or projection.

Average common evaluation draws over seeds first. For PRISM use 10,000 paired resamples of whole users with replacement, retaining all their prompts and dividing by the number of sampled prompts in each draw. Cluster sizes can differ. Recompute the minimum across group means inside every draw. Paired swaps use one sign per user. PKU has prompt identifiers only. Apply Holm correction across reported policy contrasts. Do not count repeated prompts as new training seeds.

## Validation uncertainty

The three fitted heads and their feature caches are replayed on the original validation users to verify all counts. Clustered intervals and paired contrasts for the heads were added after observing the validation outcomes. The resampling unit is a user within each reported panel. Paired swaps and Holm correction cover all head pairs across the overall and age panels. This descriptive follow-up does not change selection or authorize additional training.

## Commands

In the v2 worktree use the following commands with the provisioned data and models. The validation and diagnostic jobs run independently from policy optimization and cache each completed shard.

```bash
source env_v2.sh
export PYTHONUTF8=1 LC_ALL=C.UTF-8
python -m unittest 10_LC_NBA.test_overhaul realv2.tests.test_priority
python -m 10_LC_NBA.preference
python -m 10_LC_NBA.boundary
./run_v2.sh
./run_v2.sh status
```
