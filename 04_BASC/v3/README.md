# Reproducing the isolated BASC-v3 experiment

Run from the repository root on `12.12_v3`. The original v2 worktree and GPU queue are independent. The scripts deliberately hide CUDA in the simulator workers. Each worker uses one CPU thread. Use a **new** BASC_HOME for a clean training run. The v3 environment sources no v2 queue scripts.

The experiment uses the unmodified [Overcooked-AI source at 739950a](https://github.com/HumanCompatibleAI/overcooked_ai/tree/739950a079cdaed5a44fcc662efc40244c205d06), version 2.0.0. Place its checkout at `$BASC_HOME/src/overcooked`. Preparation checks the Git blob IDs of both training files and the two dynamics modules. On this host `env.sh` uses the installed interpreter and game libraries from the v2 environment read-only. Elsewhere use a virtual environment on PATH with the same packages and set BASE to a new parent directory. Recorded versions were Python 3.12.3, torch 2.5.1+cu124, NumPy 2.1.3, SciPy 1.15.3, pandas 2.2.3, matplotlib 3.9.2, gymnasium 1.1.1, pygame 2.6.1 and dill 0.3.8. This is a source import outside the upstream packaging bounds for Python and NumPy. The rollout assertions check horizon, opening lossless encodings and sparse-score agreement with the upstream episode statistics.

```bash
export BASC_HOME=/root/autodl-tmp/v3_basc
source 04_BASC/v3/env.sh
python -m v3.data
python -m unittest -v v3.test_public
04_BASC/v3/workflow.sh 0
tail -f "$LAB/workflow.log"
```

The supervisor runs via nohup and serializes runs with flock. The first command for the panel is also available individually as `04_BASC/v3/run.sh stage1`. In this experiment the supervisor was queued behind that command and verified the complete cache before diagnosis. It creates the stage 1 artifacts before stage 2 can start. On an interrupted run repeat the same workflow command after the prior process exits. A training checkpoint stores the leader, critic, all optimizers, imitation network where applicable, population snapshots and sampling weights every five episodes. Deployment progress is saved after each complete chain. Action draws, initialization and sampling schedules are deterministic. A partial chain restarts at its beginning. Checkpoints are local in `$LAB/panel` under source-specific keys. Rebuild preparation when changing the data source or warm start.

Follow the recorded optimization log for any subsequent revisions. Run `04_BASC/v3/workflow.sh 1` or `04_BASC/v3/workflow.sh 2` only in order after the preceding negative decision. The first passing dev round closes selection and triggers the test using only the frozen policies. A failed gate leaves test draws untouched. The split controls simulator draws and never uses a held-out gameplay file. The first stage training CSV covers the baselines. Later training CSVs cover the additional variants. Every evaluation CSV contains one row per game and includes both seating roles. The row-level analysis is reproducible using the CSVs alone with the same Python imports, without training weights.

```bash
source 04_BASC/v3/env.sh
python -m v3.report --verify
```

The inherited v2 code supplies the board encoding, data loaders, public warm start, self-play populations, atomic cache helpers and paired statistics. The v3 learner and simulator have their own update functions. No v2 treatment, HVP, barrier or Lagrange multiplier is active in BASC-v3.

### Replays and verification

The post hoc sensitivity audit takes one completed development revision number. It always reads development weights. The offline analysis compares predictions with assigned cost only after the black-box forward pass. Each chain has to reproduce all five score and work records. One can run the audit while later development jobs use other cores.

```bash
source 04_BASC/v3/env.sh
PROBE_WORKERS=2 python -m v3.probe 0
# Repeat with the other completed revision numbers.
python -m v3.report
python -m v3.report --verify
```

The report command reads the stored row-level CSVs, the decision files and the replay CSVs. Verification checks the aggregate JSONs, both reports, the optimization log, 300-dpi metadata, file digests and an independent exact-score gate. For an audit of published results, run only the verification command. The generated `audit_v3.json` covers v3 source files and the released artifacts, excluding itself. An optimizer restart is separately tested by comparing the next parameter update bit for bit.
