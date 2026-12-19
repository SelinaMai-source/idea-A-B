# Development decisions

## Revision 0

Use a unit adaptation rate and a two-point window tolerance.

SafetyPointGoal1-v0/20 no certified controller, SafetyPointGoal1-v0/20 cost, SafetyCarGoal1-v0/20 no certified controller, SafetyCarGoal1-v0/20 cost, SafetyPointButton1-v0/20 no certified controller, SafetyPointGoal1-v0/30 cost, SafetyCarGoal1-v0/30 no certified controller, SafetyCarGoal1-v0/30 cost, SafetyPointButton1-v0/30 no certified controller, SafetyPointGoal1-v0/40 no certified controller, SafetyPointGoal1-v0/40 cost, SafetyCarGoal1-v0/40 no certified controller, SafetyCarGoal1-v0/40 cost, SafetyPointButton1-v0/40 no certified controller, SafetyPointGoal1-v0/0 no certified controller, SafetyPointGoal1-v0/0 cost, SafetyCarGoal1-v0/0 no certified controller, SafetyCarGoal1-v0/0 cost, SafetyPointButton1-v0/0 no certified controller, SafetyPointGoal1-v0/switch no certified controller, SafetyPointGoal1-v0/switch cost, SafetyCarGoal1-v0/switch no certified controller, SafetyCarGoal1-v0/switch cost, SafetyPointButton1-v0/switch no certified controller

Certified Dual-Tail RSI · cvar5 -23.455621, episode_cost 5.491667, upper_cost 32.100000, clean_return -20.809420

PPO-Lagrangian · cvar5 -8.794673, episode_cost 24.983333, upper_cost 161.500000, clean_return -4.058144

SAC-Lagrangian · cvar5 -9.259616, episode_cost 36.073333, upper_cost 354.266667, clean_return -1.511503

WCSAC · cvar5 -10.914255, episode_cost 31.796667, upper_cost 338.000000, clean_return -3.516473

NG-CVaR-SI-v3 · cvar5 -13.190765, episode_cost 55.411667, upper_cost 440.733333, clean_return -3.065005

Greedy Uncertified RSI · cvar5 -9.949592, episode_cost 74.821667, upper_cost 438.766667, clean_return -1.182643

No-Regression-Gate · cvar5 -23.455621, episode_cost 5.491667, upper_cost 32.100000, clean_return -20.809420

## Revision 1

Reduce the rate to stabilize the dual controller.

SafetyPointGoal1-v0/20 cost, SafetyCarGoal1-v0/20 no certified controller, SafetyCarGoal1-v0/20 cost, SafetyPointButton1-v0/20 cost, SafetyPointGoal1-v0/30 cost, SafetyCarGoal1-v0/30 no certified controller, SafetyCarGoal1-v0/30 cost, SafetyPointButton1-v0/30 no certified controller, SafetyPointGoal1-v0/40 no certified controller, SafetyPointGoal1-v0/40 cost, SafetyCarGoal1-v0/40 no certified controller, SafetyCarGoal1-v0/40 cost, SafetyPointButton1-v0/40 no certified controller, SafetyPointGoal1-v0/0 no certified controller, SafetyPointGoal1-v0/0 cost, SafetyCarGoal1-v0/0 no certified controller, SafetyCarGoal1-v0/0 cost, SafetyPointButton1-v0/0 no certified controller, SafetyPointGoal1-v0/switch no certified controller, SafetyPointGoal1-v0/switch cost, SafetyCarGoal1-v0/switch no certified controller, SafetyCarGoal1-v0/switch cost, SafetyPointButton1-v0/switch no certified controller

Certified Dual-Tail RSI · cvar5 -23.539580, episode_cost 6.151667, upper_cost 38.000000, clean_return -19.520136

PPO-Lagrangian · cvar5 -8.794673, episode_cost 24.983333, upper_cost 161.500000, clean_return -4.058144

SAC-Lagrangian · cvar5 -9.259616, episode_cost 36.073333, upper_cost 354.266667, clean_return -1.511503

WCSAC · cvar5 -10.914255, episode_cost 31.796667, upper_cost 338.000000, clean_return -3.516473

NG-CVaR-SI-v3 · cvar5 -13.190765, episode_cost 55.411667, upper_cost 440.733333, clean_return -3.065005

Greedy Uncertified RSI · cvar5 -7.315174, episode_cost 82.123333, upper_cost 674.600000, clean_return -0.992583

No-Regression-Gate · cvar5 -23.539580, episode_cost 6.151667, upper_cost 38.000000, clean_return -19.520136

## Revision 2

Use a conservative rate and a tighter performance bound.

No-Regression-Gate exceeds full on cvar5, SafetyCarGoal1-v0/20 cost, SafetyPointButton1-v0/20 no certified controller, SafetyPointGoal1-v0/30 cost, SafetyCarGoal1-v0/30 no certified controller, SafetyCarGoal1-v0/30 cost, SafetyPointButton1-v0/30 no certified controller, SafetyPointGoal1-v0/40 no certified controller, SafetyPointGoal1-v0/40 cost, SafetyCarGoal1-v0/40 cost, SafetyPointButton1-v0/40 no certified controller, SafetyPointGoal1-v0/0 no certified controller, SafetyPointGoal1-v0/0 cost, SafetyCarGoal1-v0/0 no certified controller, SafetyCarGoal1-v0/0 cost, SafetyPointButton1-v0/0 no certified controller, SafetyPointGoal1-v0/switch no certified controller, SafetyPointGoal1-v0/switch cost, SafetyCarGoal1-v0/switch no certified controller, SafetyCarGoal1-v0/switch cost, SafetyPointButton1-v0/switch no certified controller

Certified Dual-Tail RSI · cvar5 -21.045930, episode_cost 8.631667, upper_cost 61.833333, clean_return -18.362095

PPO-Lagrangian · cvar5 -8.794673, episode_cost 24.983333, upper_cost 161.500000, clean_return -4.058144

SAC-Lagrangian · cvar5 -9.259616, episode_cost 36.073333, upper_cost 354.266667, clean_return -1.511503

WCSAC · cvar5 -10.914255, episode_cost 31.796667, upper_cost 338.000000, clean_return -3.516473

NG-CVaR-SI-v3 · cvar5 -13.190765, episode_cost 55.411667, upper_cost 440.733333, clean_return -3.065005

Greedy Uncertified RSI · cvar5 -8.052490, episode_cost 60.401667, upper_cost 472.966667, clean_return -1.123767

No-Regression-Gate · cvar5 -20.893160, episode_cost 8.785000, upper_cost 62.266667, clean_return -17.905002
