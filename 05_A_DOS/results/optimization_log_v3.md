# Development decisions

## Seed 17 · revision 0

Calibrate the GRU and regress immediate and continuation values backward with a ridge head.

Failed checks (8)

No-History/soup_gain, No-Wait-Cost/soup_gain, Myopic/dual_gap, Myopic/soup_gain, Fixed-Threshold/soup_gain, Single-Step/soup_gain, Sliding-GRU/soup_gain, ReAct-Proactive/soup_gain

A-DOS-v3 — utility -0.179244, auc 0.335876, dual_gap 0.024351, soup_gain 0.000000, autonomy 1.000000

No-History — utility -0.187365, auc 0.274923, dual_gap 0.047641, soup_gain 0.000000, autonomy 1.000000

No-Wait-Cost — utility -0.183340, auc 0.323101, dual_gap 0.025436, soup_gain 0.000000, autonomy 1.000000

Myopic — utility -0.184471, auc 0.313674, dual_gap 0.009036, soup_gain 0.000000, autonomy 1.000000

Fixed-Threshold — utility -0.295090, auc 0.230558, dual_gap 0.147030, soup_gain 0.150000, autonomy 0.968254

Single-Step — utility -0.213989, auc 0.262805, dual_gap 0.065120, soup_gain 0.000000, autonomy 1.000000

Sliding-GRU — utility -0.204471, auc 0.286431, dual_gap 0.029036, soup_gain 0.000000, autonomy 1.000000

ReAct-Proactive — utility -0.260391, auc 0.260487, dual_gap 0.085404, soup_gain 0.250000, autonomy 1.000000

## Seed 17 · revision 1

Increase shrinkage in the continuation head to reduce unstable margins in rare deadlock nodes.

Failed checks (13)

No-History/utility, No-History/soup_gain, No-Wait-Cost/utility, No-Wait-Cost/auc, No-Wait-Cost/soup_gain, Myopic/utility, Myopic/dual_gap, Myopic/soup_gain, Fixed-Threshold/soup_gain, Single-Step/soup_gain, Sliding-GRU/dual_gap, Sliding-GRU/soup_gain, ReAct-Proactive/soup_gain

A-DOS-v3 — utility -0.199605, auc 0.314442, dual_gap 0.045255, soup_gain 0.000000, autonomy 1.000000

No-History — utility -0.191157, auc 0.283229, dual_gap 0.048313, soup_gain 0.000000, autonomy 1.000000

No-Wait-Cost — utility -0.199605, auc 0.319913, dual_gap 0.045255, soup_gain 0.000000, autonomy 1.000000

Myopic — utility -0.184471, auc 0.309416, dual_gap 0.009036, soup_gain 0.000000, autonomy 1.000000

Fixed-Threshold — utility -0.295090, auc 0.230558, dual_gap 0.147030, soup_gain 0.150000, autonomy 0.968254

Single-Step — utility -0.213989, auc 0.262805, dual_gap 0.065120, soup_gain 0.000000, autonomy 1.000000

Sliding-GRU — utility -0.204471, auc 0.286431, dual_gap 0.029036, soup_gain 0.000000, autonomy 1.000000

ReAct-Proactive — utility -0.260391, auc 0.260487, dual_gap 0.085404, soup_gain 0.250000, autonomy 1.000000

## Seed 17 · revision 2

Use a smaller belief representation and earlier stopping of the hazard fit to reduce overconfidence.

Failed checks (10)

inactive recovery or margin, No-History/soup_gain, No-Wait-Cost/soup_gain, Myopic/dual_gap, Myopic/soup_gain, Fixed-Threshold/soup_gain, Single-Step/soup_gain, Sliding-GRU/dual_gap, Sliding-GRU/soup_gain, ReAct-Proactive/soup_gain

A-DOS-v3 — utility -0.176458, auc 0.297207, dual_gap 0.032952, soup_gain 0.000000, autonomy 1.000000

No-History — utility -0.177181, auc 0.283665, dual_gap 0.039819, soup_gain 0.000000, autonomy 1.000000

No-Wait-Cost — utility -0.188507, auc 0.295146, dual_gap 0.033408, soup_gain 0.000000, autonomy 1.000000

Myopic — utility -0.177724, auc 0.293556, dual_gap 0.014518, soup_gain 0.000000, autonomy 1.000000

Fixed-Threshold — utility -0.295090, auc 0.230558, dual_gap 0.147030, soup_gain 0.150000, autonomy 0.968254

Single-Step — utility -0.213989, auc 0.262805, dual_gap 0.065120, soup_gain 0.000000, autonomy 1.000000

Sliding-GRU — utility -0.204471, auc 0.286431, dual_gap 0.029036, soup_gain 0.000000, autonomy 1.000000

ReAct-Proactive — utility -0.260391, auc 0.260487, dual_gap 0.085404, soup_gain 0.250000, autonomy 1.000000
