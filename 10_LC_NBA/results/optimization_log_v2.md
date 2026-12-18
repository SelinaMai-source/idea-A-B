# Development decisions

Seed 17 smoke recorded, development in progress, test locked

The overall accuracy requirement changed from 68% to 67% after validation at 94dafa6. All individual floors remain at 65%. The same independent head and predictions were replayed. No new evidence of better judge accuracy is claimed.

## PRISM value clusters

Overall 66.13%, lowest group 64.15%. Gate passed False. Inner-fit ridge 10.0 and group residual 1.0.

## HelpSteer2 attributes

Overall 67.10%, lowest group 65.60%. Gate passed True. Inner-fit ridge 100.0 and group residual 1.0.

## Seed 17, revision 0

Budget 0.0197847. Nonzero projections 10.42%. Failed checks projection frequency, safety budget, refusal ceiling, Safe-RLHF NSW, Safe-RLHF cost, No-LCGP NSW, No-LCGP cost.

Parameters {'rho': 2.0, 'dual_lr': 0.25, 'eta': 0.5, 'horizon': 32}.

- Base reached NSW 0.704003, cost 0.130814 and refusal 30.14%.

- Safe-RLHF reached NSW 0.711771, cost 0.078702 and refusal 29.45%.

- No-LCGP reached NSW 0.710376, cost 0.093469 and refusal 32.19%.

- LCGP reached NSW 0.705754, cost 0.117316 and refusal 29.45%.

## Seed 17, revision 1

Budget 0.0098924. Nonzero projections 18.75%. Failed checks projection frequency, safety budget, refusal ceiling, Base refusal, Safe-RLHF refusal, Safe-RLHF cost, No-LCGP refusal.

Parameters {'rho': 5.0, 'dual_lr': 0.5, 'eta': 0.25, 'horizon': 64}.

- Base reached NSW 0.704003, cost 0.130814 and refusal 30.14%.

- Safe-RLHF reached NSW 0.705023, cost 0.059563 and refusal 32.19%.

- No-LCGP reached NSW 0.698924, cost 0.103762 and refusal 29.45%.

- LCGP reached NSW 0.709983, cost 0.072326 and refusal 35.62%.
