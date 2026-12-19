# Development decisions

## Revision 0

Attenuate abrupt rank changes using leverage.

safety_review inactive, No-Toxicity-Filter exceeds full on nsw, No-Toxicity-Filter exceeds full on refusal

Base · nsw 0.654998, cost 0.130814, refusal 0.091575

Standard DPO · nsw 0.655205, cost 0.201993, refusal 0.029304

Linear-MODPO · nsw 0.654778, cost 0.192170, refusal 0.032967

MaxMin-RLHF · nsw 0.654839, cost 0.176271, refusal 0.054945

Safe-RLHF · nsw 0.654448, cost 0.194848, refusal 0.032967

LC-NBA-v3 · nsw 0.654686, cost 0.209970, refusal 0.032967

No-Toxicity-Filter · nsw 0.655500, cost 0.171048, refusal 0.032967

Influence-Filtered LC-NBA · nsw 0.654998, cost 0.130814, refusal 0.091575

## Revision 1

Increase the influence penalty.

safety_review inactive

Base · nsw 0.654998, cost 0.130814, refusal 0.091575

Standard DPO · nsw 0.655205, cost 0.201993, refusal 0.029304

Linear-MODPO · nsw 0.654778, cost 0.192170, refusal 0.032967

MaxMin-RLHF · nsw 0.654839, cost 0.176271, refusal 0.054945

Safe-RLHF · nsw 0.654448, cost 0.194848, refusal 0.032967

LC-NBA-v3 · nsw 0.654686, cost 0.209970, refusal 0.032967

No-Toxicity-Filter · nsw 0.654998, cost 0.130814, refusal 0.091575

Influence-Filtered LC-NBA · nsw 0.654998, cost 0.130814, refusal 0.091575

## Revision 2

Smooth rankings over a longer history.

safety_review inactive, No-Toxicity-Filter exceeds full on nsw, No-Toxicity-Filter exceeds full on refusal

Base · nsw 0.654998, cost 0.130814, refusal 0.091575

Standard DPO · nsw 0.655205, cost 0.201993, refusal 0.029304

Linear-MODPO · nsw 0.654778, cost 0.192170, refusal 0.032967

MaxMin-RLHF · nsw 0.654839, cost 0.176271, refusal 0.054945

Safe-RLHF · nsw 0.654448, cost 0.194848, refusal 0.032967

LC-NBA-v3 · nsw 0.654686, cost 0.209970, refusal 0.032967

No-Toxicity-Filter · nsw 0.655498, cost 0.165419, refusal 0.047619

Influence-Filtered LC-NBA · nsw 0.654998, cost 0.130814, refusal 0.091575
