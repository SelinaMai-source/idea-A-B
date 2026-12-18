# Four-direction v3 study

The worktree starts at `56e04ca`. Shared code matches `fbe1a26`. The extra v2 commit `97c372c` contains results only. The v2 supervisor stopped after a successful reload and fsync of the seed-17 revision-2 Safe-RLHF checkpoint at step 16. Its SHA-256 is `158048e520e24022e77654ba7feace49a2e813fa37231b6051dd99ca3c9c1a11`. The retired 04 and 06 trees are frozen at the initial v3 revision.

Use `bash run_v3.sh` in the v3 worktree to start or resume, and `bash run_v3.sh status` to inspect progress. The detached supervisor holds exclusive queue and hardware locks. It executes 03 → 05 → 10 → 08. Each stage must publish a verified commit on origin before the next stage can start. Per-run data and model checkpoints remain in the local v3 store. Git contains code, manifests, aggregate outcomes and figures only.

The first development seed is 17. Two additional designs at most can be assessed on this same seed. A failed prerequisite or failed final development screen keeps test data closed. An approved decision is frozen by hash before seeds 42, 123, 2026, 777 and 999, with only the first three used for the language model studies. Exploratory development results cannot support multi-seed significance claims.

Input records are in [panel inputs](reports/v2/panel_inputs.json), [alignment inputs](reports/v2/lcgp_assets.json) and [splits](reports/v2/lcgp_splits.json). The pinned ArmoRM revision is `eb2676d20da2f2d41082289d23c59b9f7427f955`. Run `python -m suite3.armo_assets` after sourcing `env_v3.sh` to fetch and hash-check the four official shards. Only the tensor files and tokenizer are consumed.
