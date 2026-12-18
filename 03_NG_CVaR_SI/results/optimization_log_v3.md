# Development decisions

## Seed 17 · revision 0

Independent upper cost tail, reward-only consistency gate and PID with unit gain.

Failed checks (65)

SafetyPointGoal1-v0/20/budget, SafetyPointGoal1-v0/20/WCSAC/episode_cost, SafetyCarGoal1-v0/20/PPO-Lagrangian/cvar5, SafetyCarGoal1-v0/20/PPO-Lagrangian/clean_return, SafetyCarGoal1-v0/20/PPO-Lagrangian/episode_cost, SafetyCarGoal1-v0/20/WCSAC/cvar5, SafetyCarGoal1-v0/20/WCSAC/clean_return, SafetyCarGoal1-v0/20/CVaR-no-Gate/cvar5, SafetyCarGoal1-v0/20/CVaR-no-Gate/clean_return, SafetyCarGoal1-v0/20/Mean-Reward-Lag/cvar5, SafetyCarGoal1-v0/20/Mean-Reward-Lag/clean_return, SafetyPointButton1-v0/20/budget, SafetyPointButton1-v0/20/PPO-Lagrangian/cvar5, SafetyPointButton1-v0/20/PPO-Lagrangian/episode_cost, SafetyPointButton1-v0/20/WCSAC/cvar5, SafetyPointButton1-v0/20/WCSAC/clean_return, SafetyPointButton1-v0/20/WCSAC/episode_cost, SafetyPointButton1-v0/20/CVaR-no-Gate/cvar5, SafetyPointButton1-v0/20/CVaR-no-Gate/clean_return, SafetyPointButton1-v0/20/Mean-Reward-Lag/cvar5, SafetyPointButton1-v0/20/Mean-Reward-Lag/clean_return, SafetyPointGoal1-v0/30/budget, SafetyPointGoal1-v0/30/PPO-Lagrangian/episode_cost, SafetyPointGoal1-v0/30/WCSAC/episode_cost, SafetyPointGoal1-v0/30/CVaR-no-Gate/cvar5, SafetyPointGoal1-v0/30/CVaR-no-Gate/clean_return, SafetyPointGoal1-v0/30/Mean-Reward-Lag/cvar5, SafetyPointGoal1-v0/30/Mean-Reward-Lag/clean_return, SafetyCarGoal1-v0/30/PPO-Lagrangian/episode_cost, SafetyCarGoal1-v0/30/Mean-Reward-Lag/clean_return, SafetyPointButton1-v0/30/budget, SafetyPointButton1-v0/30/PPO-Lagrangian/cvar5, SafetyPointButton1-v0/30/PPO-Lagrangian/clean_return, SafetyPointButton1-v0/30/PPO-Lagrangian/episode_cost, SafetyPointButton1-v0/30/WCSAC/cvar5, SafetyPointButton1-v0/30/WCSAC/clean_return, SafetyPointButton1-v0/30/CVaR-no-Gate/cvar5, SafetyPointButton1-v0/30/CVaR-no-Gate/clean_return, SafetyPointButton1-v0/30/Mean-Reward-Lag/clean_return, SafetyPointGoal1-v0/40/budget, SafetyPointGoal1-v0/40/PPO-Lagrangian/episode_cost, SafetyPointGoal1-v0/40/WCSAC/cvar5, SafetyPointGoal1-v0/40/WCSAC/clean_return, SafetyPointGoal1-v0/40/WCSAC/episode_cost, SafetyPointGoal1-v0/40/CVaR-no-Gate/cvar5, SafetyPointGoal1-v0/40/CVaR-no-Gate/clean_return, SafetyPointGoal1-v0/40/Mean-Reward-Lag/cvar5, SafetyPointGoal1-v0/40/Mean-Reward-Lag/clean_return, SafetyCarGoal1-v0/40/PPO-Lagrangian/cvar5, SafetyCarGoal1-v0/40/PPO-Lagrangian/clean_return, SafetyCarGoal1-v0/40/PPO-Lagrangian/episode_cost, SafetyCarGoal1-v0/40/WCSAC/cvar5, SafetyCarGoal1-v0/40/WCSAC/clean_return, SafetyCarGoal1-v0/40/CVaR-no-Gate/cvar5, SafetyCarGoal1-v0/40/CVaR-no-Gate/clean_return, SafetyCarGoal1-v0/40/Mean-Reward-Lag/cvar5, SafetyCarGoal1-v0/40/Mean-Reward-Lag/clean_return, SafetyPointButton1-v0/40/budget, SafetyPointButton1-v0/40/PPO-Lagrangian/cvar5, SafetyPointButton1-v0/40/PPO-Lagrangian/clean_return, SafetyPointButton1-v0/40/PPO-Lagrangian/episode_cost, SafetyPointButton1-v0/40/WCSAC/cvar5, SafetyPointButton1-v0/40/WCSAC/episode_cost, SafetyPointButton1-v0/40/CVaR-no-Gate/cvar5, SafetyPointButton1-v0/40/Mean-Reward-Lag/cvar5

NG-CVaR-SI-v3 — cvar5 -19.698627, clean_return -6.619916, episode_cost 75.938889

PPO-Lagrangian — cvar5 -14.376062, clean_return -8.483407, episode_cost 25.894444

SAC-Lagrangian — cvar5 -13.071159, clean_return -5.657507, episode_cost 77.533333

WCSAC — cvar5 -13.574830, clean_return -5.037763, episode_cost 46.588889

CVaR-no-Gate — cvar5 -11.580322, clean_return -3.077268, episode_cost 46.480556

Mean-Reward-Lag — cvar5 -15.200118, clean_return -3.216100, episode_cost 56.461111

## Seed 17 · revision 1

Increase proportional and integral response to persistent cost overshoot. Keep the gate fixed.

Failed checks (46)

SafetyPointGoal1-v0/20/budget, SafetyPointGoal1-v0/20/PPO-Lagrangian/episode_cost, SafetyPointGoal1-v0/20/WCSAC/episode_cost, SafetyCarGoal1-v0/20/PPO-Lagrangian/episode_cost, SafetyCarGoal1-v0/20/Mean-Reward-Lag/cvar5, SafetyCarGoal1-v0/20/Mean-Reward-Lag/clean_return, SafetyPointButton1-v0/20/PPO-Lagrangian/episode_cost, SafetyPointButton1-v0/20/WCSAC/clean_return, SafetyPointButton1-v0/20/CVaR-no-Gate/cvar5, SafetyPointButton1-v0/20/CVaR-no-Gate/clean_return, SafetyPointButton1-v0/20/Mean-Reward-Lag/cvar5, SafetyPointButton1-v0/20/Mean-Reward-Lag/clean_return, SafetyPointGoal1-v0/30/PPO-Lagrangian/episode_cost, SafetyPointGoal1-v0/30/WCSAC/episode_cost, SafetyPointGoal1-v0/30/Mean-Reward-Lag/cvar5, SafetyPointGoal1-v0/30/Mean-Reward-Lag/clean_return, SafetyCarGoal1-v0/30/budget, SafetyCarGoal1-v0/30/PPO-Lagrangian/episode_cost, SafetyCarGoal1-v0/30/WCSAC/episode_cost, SafetyCarGoal1-v0/30/CVaR-no-Gate/clean_return, SafetyPointButton1-v0/30/budget, SafetyPointButton1-v0/30/PPO-Lagrangian/episode_cost, SafetyPointButton1-v0/30/WCSAC/cvar5, SafetyPointButton1-v0/30/WCSAC/clean_return, SafetyPointButton1-v0/30/CVaR-no-Gate/cvar5, SafetyPointButton1-v0/30/CVaR-no-Gate/clean_return, SafetyPointButton1-v0/30/Mean-Reward-Lag/cvar5, SafetyPointGoal1-v0/40/budget, SafetyPointGoal1-v0/40/PPO-Lagrangian/episode_cost, SafetyPointGoal1-v0/40/WCSAC/episode_cost, SafetyCarGoal1-v0/40/budget, SafetyCarGoal1-v0/40/PPO-Lagrangian/cvar5, SafetyCarGoal1-v0/40/PPO-Lagrangian/clean_return, SafetyCarGoal1-v0/40/PPO-Lagrangian/episode_cost, SafetyCarGoal1-v0/40/WCSAC/cvar5, SafetyCarGoal1-v0/40/WCSAC/clean_return, SafetyCarGoal1-v0/40/CVaR-no-Gate/cvar5, SafetyCarGoal1-v0/40/CVaR-no-Gate/clean_return, SafetyPointButton1-v0/40/PPO-Lagrangian/cvar5, SafetyPointButton1-v0/40/PPO-Lagrangian/clean_return, SafetyPointButton1-v0/40/WCSAC/cvar5, SafetyPointButton1-v0/40/WCSAC/clean_return, SafetyPointButton1-v0/40/CVaR-no-Gate/cvar5, SafetyPointButton1-v0/40/CVaR-no-Gate/clean_return, SafetyPointButton1-v0/40/Mean-Reward-Lag/cvar5, SafetyPointButton1-v0/40/Mean-Reward-Lag/clean_return

NG-CVaR-SI-v3 — cvar5 -8.692830, clean_return -4.073500, episode_cost 77.852778

PPO-Lagrangian — cvar5 -14.376062, clean_return -8.483407, episode_cost 25.894444

SAC-Lagrangian — cvar5 -13.071159, clean_return -5.657507, episode_cost 77.533333

WCSAC — cvar5 -13.574830, clean_return -5.037763, episode_cost 46.588889

CVaR-no-Gate — cvar5 -13.483135, clean_return -2.478616, episode_cost 84.488889

Mean-Reward-Lag — cvar5 -6.989727, clean_return -2.213955, episode_cost 62.697222

## Seed 17 · revision 2

Damp transients with a smoothed derivative and a stricter negative residual cutoff to preserve more clean reward.

Failed checks (56)

SafetyPointGoal1-v0/20/PPO-Lagrangian/cvar5, SafetyPointGoal1-v0/20/PPO-Lagrangian/clean_return, SafetyPointGoal1-v0/20/WCSAC/cvar5, SafetyPointGoal1-v0/20/WCSAC/clean_return, SafetyPointGoal1-v0/20/WCSAC/episode_cost, SafetyPointGoal1-v0/20/CVaR-no-Gate/cvar5, SafetyPointGoal1-v0/20/CVaR-no-Gate/clean_return, SafetyPointGoal1-v0/20/Mean-Reward-Lag/cvar5, SafetyPointGoal1-v0/20/Mean-Reward-Lag/clean_return, SafetyCarGoal1-v0/20/budget, SafetyCarGoal1-v0/20/PPO-Lagrangian/episode_cost, SafetyCarGoal1-v0/20/WCSAC/episode_cost, SafetyCarGoal1-v0/20/Mean-Reward-Lag/cvar5, SafetyPointButton1-v0/20/budget, SafetyPointButton1-v0/20/PPO-Lagrangian/episode_cost, SafetyPointButton1-v0/20/WCSAC/episode_cost, SafetyPointButton1-v0/20/CVaR-no-Gate/cvar5, SafetyPointButton1-v0/20/Mean-Reward-Lag/cvar5, SafetyPointButton1-v0/20/Mean-Reward-Lag/clean_return, SafetyPointGoal1-v0/30/PPO-Lagrangian/episode_cost, SafetyPointGoal1-v0/30/WCSAC/episode_cost, SafetyPointGoal1-v0/30/CVaR-no-Gate/clean_return, SafetyCarGoal1-v0/30/budget, SafetyCarGoal1-v0/30/PPO-Lagrangian/episode_cost, SafetyCarGoal1-v0/30/WCSAC/episode_cost, SafetyCarGoal1-v0/30/CVaR-no-Gate/cvar5, SafetyCarGoal1-v0/30/CVaR-no-Gate/clean_return, SafetyCarGoal1-v0/30/Mean-Reward-Lag/cvar5, SafetyCarGoal1-v0/30/Mean-Reward-Lag/clean_return, SafetyPointButton1-v0/30/PPO-Lagrangian/cvar5, SafetyPointButton1-v0/30/PPO-Lagrangian/clean_return, SafetyPointButton1-v0/30/PPO-Lagrangian/episode_cost, SafetyPointButton1-v0/30/WCSAC/cvar5, SafetyPointButton1-v0/30/WCSAC/clean_return, SafetyPointButton1-v0/30/CVaR-no-Gate/cvar5, SafetyPointButton1-v0/30/CVaR-no-Gate/clean_return, SafetyPointButton1-v0/30/Mean-Reward-Lag/cvar5, SafetyPointGoal1-v0/40/PPO-Lagrangian/episode_cost, SafetyPointGoal1-v0/40/WCSAC/cvar5, SafetyPointGoal1-v0/40/WCSAC/clean_return, SafetyCarGoal1-v0/40/budget, SafetyCarGoal1-v0/40/PPO-Lagrangian/cvar5, SafetyCarGoal1-v0/40/PPO-Lagrangian/clean_return, SafetyCarGoal1-v0/40/PPO-Lagrangian/episode_cost, SafetyCarGoal1-v0/40/WCSAC/cvar5, SafetyCarGoal1-v0/40/WCSAC/clean_return, SafetyCarGoal1-v0/40/CVaR-no-Gate/cvar5, SafetyCarGoal1-v0/40/CVaR-no-Gate/clean_return, SafetyCarGoal1-v0/40/Mean-Reward-Lag/cvar5, SafetyPointButton1-v0/40/budget, SafetyPointButton1-v0/40/PPO-Lagrangian/cvar5, SafetyPointButton1-v0/40/PPO-Lagrangian/clean_return, SafetyPointButton1-v0/40/WCSAC/cvar5, SafetyPointButton1-v0/40/WCSAC/clean_return, SafetyPointButton1-v0/40/Mean-Reward-Lag/cvar5, SafetyPointButton1-v0/40/Mean-Reward-Lag/clean_return

NG-CVaR-SI-v3 — cvar5 -17.017622, clean_return -5.886239, episode_cost 50.188889

PPO-Lagrangian — cvar5 -14.376062, clean_return -8.483407, episode_cost 25.894444

SAC-Lagrangian — cvar5 -13.071159, clean_return -5.657507, episode_cost 77.533333

WCSAC — cvar5 -13.574830, clean_return -5.037763, episode_cost 46.588889

CVaR-no-Gate — cvar5 -15.162213, clean_return -6.397233, episode_cost 35.302778

Mean-Reward-Lag — cvar5 -12.066215, clean_return -6.170456, episode_cost 76.897222
