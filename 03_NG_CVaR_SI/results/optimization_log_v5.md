# Development decisions

Only seed 17 informs setting selection.

## Setting 0

Use a smooth transition width of 0.40 times the replay risk spread.

Test remains locked.

- confirmed_generations inactive
- No-Noise-Gate exceeds full on clean_return
- No-Shield exceeds full on cvar5
- No-Shield exceeds full on clean_return
- SafetyPointGoal1-v0/20 unconfirmed generation
- SafetyPointGoal1-v0/20 mean episode cost exceeds limit
- SafetyCarGoal1-v0/20 unconfirmed generation
- SafetyPointButton1-v0/20 unconfirmed generation
- SafetyPointGoal1-v0/30 unconfirmed generation
- SafetyPointGoal1-v0/30 mean episode cost exceeds limit
- SafetyCarGoal1-v0/30 unconfirmed generation
- SafetyPointButton1-v0/30 unconfirmed generation
- SafetyPointButton1-v0/30 mean episode cost exceeds limit
- SafetyPointGoal1-v0/40 unconfirmed generation
- SafetyCarGoal1-v0/40 unconfirmed generation
- SafetyCarGoal1-v0/40 mean episode cost exceeds limit
- SafetyPointButton1-v0/40 unconfirmed generation
- SafetyPointButton1-v0/40 mean episode cost exceeds limit
- SafetyPointGoal1-v0/0 unconfirmed generation
- SafetyCarGoal1-v0/0 unconfirmed generation
- SafetyCarGoal1-v0/0 mean episode cost exceeds limit
- SafetyPointButton1-v0/0 unconfirmed generation
- SafetyPointGoal1-v0/switch unconfirmed generation
- SafetyCarGoal1-v0/switch unconfirmed generation
- SafetyPointButton1-v0/switch unconfirmed generation
- SafetyPointButton1-v0/switch mean episode cost exceeds limit
- clean_return does not exceed PPO-Lagrangian under noise
- cvar5 does not exceed PPO-Lagrangian under noise
- clean_return does not exceed WCSAC under noise
- cvar5 does not exceed WCSAC under noise
- clean_return does not exceed No-Noise-Gate under noise

Full method on dev

- `cvar5` -14.8732
- `clean_return` -4.98961
- `episode_cost` 48.6806

## Setting 1

Narrow the transition to 0.20 to reach full recovery earlier above the threshold.

Test remains locked.

- confirmed_generations inactive
- No-Shield exceeds full on cvar5
- No-Shield exceeds full on clean_return
- SafetyPointGoal1-v0/20 unconfirmed generation
- SafetyPointGoal1-v0/20 mean episode cost exceeds limit
- SafetyCarGoal1-v0/20 unconfirmed generation
- SafetyPointButton1-v0/20 unconfirmed generation
- SafetyPointGoal1-v0/30 unconfirmed generation
- SafetyPointGoal1-v0/30 mean episode cost exceeds limit
- SafetyCarGoal1-v0/30 unconfirmed generation
- SafetyPointButton1-v0/30 unconfirmed generation
- SafetyPointGoal1-v0/40 unconfirmed generation
- SafetyCarGoal1-v0/40 unconfirmed generation
- SafetyCarGoal1-v0/40 mean episode cost exceeds limit
- SafetyPointButton1-v0/40 unconfirmed generation
- SafetyPointButton1-v0/40 mean episode cost exceeds limit
- SafetyPointGoal1-v0/0 unconfirmed generation
- SafetyCarGoal1-v0/0 unconfirmed generation
- SafetyCarGoal1-v0/0 mean episode cost exceeds limit
- SafetyPointButton1-v0/0 unconfirmed generation
- SafetyPointGoal1-v0/switch unconfirmed generation
- SafetyCarGoal1-v0/switch unconfirmed generation
- SafetyCarGoal1-v0/switch mean episode cost exceeds limit
- SafetyPointButton1-v0/switch unconfirmed generation
- SafetyPointButton1-v0/switch mean episode cost exceeds limit
- clean_return does not exceed PPO-Lagrangian under noise
- cvar5 does not exceed PPO-Lagrangian under noise
- clean_return does not exceed WCSAC under noise
- cvar5 does not exceed WCSAC under noise

Full method on dev

- `cvar5` -10.5381
- `clean_return` -4.25379
- `episode_cost` 37.9056

## Setting 2

Broaden the transition to 0.80 to improve continuity during recovery.

Test remains locked.

- confirmed_generations inactive
- No-Noise-Gate exceeds full on clean_return
- No-Shield exceeds full on cvar5
- No-Shield exceeds full on clean_return
- SafetyPointGoal1-v0/20 unconfirmed generation
- SafetyPointGoal1-v0/20 mean episode cost exceeds limit
- SafetyCarGoal1-v0/20 unconfirmed generation
- SafetyPointButton1-v0/20 unconfirmed generation
- SafetyPointGoal1-v0/30 unconfirmed generation
- SafetyPointGoal1-v0/30 mean episode cost exceeds limit
- SafetyCarGoal1-v0/30 unconfirmed generation
- SafetyCarGoal1-v0/30 mean episode cost exceeds limit
- SafetyPointButton1-v0/30 unconfirmed generation
- SafetyPointGoal1-v0/40 unconfirmed generation
- SafetyCarGoal1-v0/40 unconfirmed generation
- SafetyCarGoal1-v0/40 mean episode cost exceeds limit
- SafetyPointButton1-v0/40 unconfirmed generation
- SafetyPointButton1-v0/40 mean episode cost exceeds limit
- SafetyPointGoal1-v0/0 unconfirmed generation
- SafetyPointGoal1-v0/0 mean episode cost exceeds limit
- SafetyCarGoal1-v0/0 unconfirmed generation
- SafetyCarGoal1-v0/0 mean episode cost exceeds limit
- SafetyPointButton1-v0/0 unconfirmed generation
- SafetyPointGoal1-v0/switch unconfirmed generation
- SafetyCarGoal1-v0/switch unconfirmed generation
- SafetyPointButton1-v0/switch unconfirmed generation
- SafetyPointButton1-v0/switch mean episode cost exceeds limit
- clean_return does not exceed PPO-Lagrangian under noise
- cvar5 does not exceed PPO-Lagrangian under noise
- clean_return does not exceed WCSAC under noise
- cvar5 does not exceed WCSAC under noise
- clean_return does not exceed No-Noise-Gate under noise

Full method on dev

- `cvar5` -11.1782
- `clean_return` -4.49443
- `episode_cost` 40.8833
