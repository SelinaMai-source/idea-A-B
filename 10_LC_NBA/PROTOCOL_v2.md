# LC-NBA · rank-16 development gates

[Seed-17 development review](results/seed17_r0/README.md) · [Preserved interim results](results/interim_v2/README.md) · [Stop receipt](results/archive_ded18c1/stop.json) · [Inputs](../reports/v2/lcgp_splits.json) · [Model hashes](../reports/v2/lcgp_assets.json)

## Value-based partitions

The [prior study](https://github.com/SelinaMai-source/idea-A-B/blob/ef00bc0/10_LC_NBA/REPORT.md) used age buckets. Here, age never enters clustering. The frozen user and prompt pools from that study provide deduplicated inputs. Only the original policy train and judge pools are repartitioned. Earlier models from these pools are explicitly excluded, except for the PKU safety classifier fitted on separate PKU labels.

Use the eight numeric fields of PRISM `stated_prefs` in the order values, creativity, fluency, factuality, diversity, safety, personalisation and helpfulness. Remove each person's mean, then divide by the profile norm floored at one. Take 360 policy training users in deterministic hash order. Fit four equal-capacity clusters on these users by alternating Hungarian assignment and centroid means. Select minimum within-cluster squared distance out of eight deterministic starts. Only the fitted users get the capacity constraint. Assign all other users to their nearest training centroid.

Select 50 new validation users per cluster by hash from the unused part of the old training pool. The other 390 judge users provide fitting pairs. Never use pair outcomes to form clusters or select validation users. The model and diagnostic results apply to this panel. Reuse of source data from earlier experiments limits independence across studies. Keep the old dev and test pools separate. Subsample equally by cluster, using one prompt per user before adding subsequent prompts. Dev contains 60 prompts and 50 users per cluster. The locked panel contains 425 prompts and 46 users per cluster. Policy training uses the original 60/20/10/10 sampling schedule independently of the balanced evaluation allocation.

## Gate revision on 18 December 2026

At [94dafa6](https://github.com/SelinaMai-source/idea-A-B/blob/94dafa6/10_LC_NBA/REPORT.md), both judges fell below 68% overall. After inspecting the results, the investigator authorized 67% overall for exploratory development. The 65% per-group minimum still applies. The original held-out labels, prompts, weights, accuracy numerators and denominators are unchanged. All old results retain their original interpretation. Approval permits the seed-17 screen only. This threshold is not a human agreement ceiling.

The direct anonymous transfer probe for [ArmoRM](https://huggingface.co/RLHFlow/ArmoRM-Llama3-8B-v0.1/tree/eb2676d20da2f2d41082289d23c59b9f7427f955) retrieved one 8 MiB range from each weight shard. The four transfers returned HTTP 206 in 10.59, 11.51, 18.70 and 11.42 seconds respectively. The already validated Qwen head was available for immediate local scoring. This run makes no comparative accuracy or inference latency claim for ArmoRM.

## Execution order

1. Fit a ranking head on frozen Qwen2.5-7B-Instruct representations. Choose ridge and group residual strength on an internal fitting split separated by user. Only accept PRISM with at least 40 independent users and 150 pairs per group, 65% accuracy in every group and 67% overall. A group below 65% on a sufficiently populated panel activates the alternative. An overall-only shortfall cannot activate it.
2. The optional [HelpSteer2 attribute study](https://huggingface.co/datasets/nvidia/HelpSteer2/tree/990b2711a36180dd19d9c94b8627844866f8982a) uses the official helpfulness, correctness, coherence and complexity scales. Keep one pair per prompt and attribute if scores differ. Exclude duplicate prompts, identical responses and previous PRISM or PKU requests. Orient the comparison toward higher scores. Complexity measures sophistication, with no assumption of universal preference. There are no annotator identifiers. Report prompt counts and prompt-level uncertainty, and make no claims of demographic or stakeholder fairness from this alternative. Reserve the official validation prompts plus 400 train prompts by a fixed hash order before fitting, because the official complexity axis has fewer than 150 non-ties. Report each panel separately. Allocate the next 2,000 prompts to independent model fitting. The remaining length-eligible pairs are available for policy utility training. Do not train any policy unless the eligible judge passes both accuracy gates. Evaluate downstream policies on the separate user-identified PRISM prompt panels under either choice.

3. After judge approval, use frozen 7B generations on each eligible PKU split to rank requests by neural safety risk. Select the highest 256 training, 160 development and 512 locked test requests separately, with stable ties. Test screening occurs only after a frozen development decision. Take an independent draw on the selected training subset and set the budget to 30% of that mean. Keep the selection and calibration draws separate from final scoring. Approval requires actual projection activation, irrespective of the selection score.
4. Construct genuine PRISM helpful-answer versus refusal pairs using sensitive terms for retrieval, followed by a frozen 7B intent, helpfulness and refusal check and a safety classifier check. Both safety training and controls receive a DPO term on these examples plus a positive-margin hinge. The safety DPO batch also contains adverse PKU pairs. No fabricated refusals are needed.
5. Only after evaluator validation and boundary preparation may Base, Safe-RLHF, No-LCGP and LCGP run on development seed 17. The full method must reach 25–65% nonzero projections, meet its safety budget, keep refusal below 12% and no higher than each control, improve NSW and reduce cost versus both learned controls. Ties fail strict comparisons. Stop after the initial setting and at most two development revisions. Record failures. No policy fitting is authorized after a failed judge screen.
6. A successful smoke run permits the two-seed dev comparison. Reuse the matched seed-17 results. Require the same refusal constraints and budget, and improve NSW, worst-group mean, conflict NSW and cost against all four ablations. Run matched 1×/5×/10× ratings and compare 15% and 60% of base cost with the selected budget on development. Freeze before a three-seed 7B evaluation with all controls and ablations plus paired 3B Base and LCGP, independent Beaver audit and five descriptive examples. Historical model-based estimates stay separate.

The initial budget is 30% of the independently estimated boundary risk. A failed smoke run below the activation interval halves this fraction subject to a 5% floor. A run above the interval doubles it subject to a 90% ceiling. Otherwise keep the previous fraction. The two predefined revisions also vary dual steps, utility scale, EMA horizon and penalty as recorded in config.yaml. Never relax the success criteria.

## Updates and inference

The optimizer uses the same inverse-frequency weights for the utility score-function term and preference DPO. Empirical utility means start at base anchors. Each observed group updates once per batch with weight (1 − γ)/(1 − γⁿ), with a separate batch count n for each group. Unobserved groups retain their previous state. The lagged group utility serves as a control variate. The Nash slope uses lagged gain relative to the anchor.

Utility and safety gradients are normalized over all trainable LoRA tensors. A positive violation and a negative cosine activate the orthogonal correction. Plain SGD without momentum uses one global scale after norm clipping so no subsequent coordinatewise preconditioner changes the projection direction. Logs distinguish positive cost excess, actual projection coefficients, gradient cosine, dual and cumulative trigger rate. Additional controls use a continuous utility gate or a scalar dual without the quadratic or projection.

Average common evaluation draws over seeds first. For PRISM use 10,000 paired resamples of whole users with replacement, retaining all their prompts and dividing by the number of sampled prompts in each draw. Cluster sizes can differ. Recompute the minimum across group means inside every draw. Paired swaps use one sign per user. PKU has prompt identifiers only. Apply Holm correction across reported policy contrasts. Do not count repeated prompts as new training seeds.

## Validation uncertainty

Replay held-out predictions from saved features and trained heads to verify all counts. Use 10,000 paired cluster draws of users on PRISM or prompts on HelpSteer2. Held-out accuracy intervals are descriptive. The policy gate is applied to the point estimate. The fallback changes the estimand and cannot isolate whether noise, capacity or sampling caused a primary judge miss.

## Commands

The standard supervisor uses nohup with GPU and series locks. It verifies each push. Directions 03, 05 and 06 have published final receipts. Recheck these receipts, then reuse 08’s saved ALFWorld actions and adapter checkpoint. Generation uses 32 rows for boundary screening and 16 for evaluation with eight-row files. Repeated smoke rounds reuse the unchanged base model comparison.

```bash
source env_v2.sh
export PYTHONUTF8=1 LC_ALL=C.UTF-8
bash 10_LC_NBA/select.sh
python -m unittest 10_LC_NBA.test_overhaul realv2.tests.test_priority
bash run_v2.sh
bash run_v2.sh status
```
