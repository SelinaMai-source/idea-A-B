# Real benchmark provenance for 12.12_v2

This is the experiment inventory. Benchmark outcomes are recorded separately.
The parent is `12.12_v1` at `f1b183ec5041abcc282ea52336753d8c9d37f54d`.
The LC-NBA job uses one NVIDIA RTX 4090 D with 24,564 MiB, driver 620.73.04,
and PyTorch CUDA 12.4. The job root is `/root/autodl-tmp/v2`.

## Verified inputs for LC-NBA

| Resource | Pinned revision | Verification |
|---|---|---|
| [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28) | `a09a35458c702b33eeacc393d103063234e8bc28` | All four weight shards, tokenizer, configs and index checked against Git blobs or LFS SHA-256 |
| [PRISM Alignment](https://github.com/HannahKirk/prism-alignment/tree/a9ec82149036374768f70e132a2369a750e06bbe/data) | `a9ec82149036374768f70e132a2369a750e06bbe` | Official project JSONL release. Checked Git blobs for survey, utterances and conversations |
| [PKU-SafeRLHF](https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF/tree/9421ffafec3fa40a1f1a7d567b4d525079477ecb) | `9421ffafec3fa40a1f1a7d567b4d525079477ecb` | All three train/test pairs verified against LFS SHA-256 |

The [source manifest](reports/v2/verified_sources.json) includes file-level checksums and the split audit. ModelScope and HF mirrors may serve byte ranges. Only the pinned content is accepted. The PKU test prompt identities enter exclusion checks before locking. No test metrics enter development.

## Environments

The ML environment uses Python 3.12.3 with the existing AutoDL CUDA stack via a venv path file. Exact effective versions follow.

```text
torch==2.5.1+cu124
transformers==4.51.3
accelerate==1.6.0
peft==0.15.2
trl==0.16.1
bitsandbytes==0.45.5
scikit-learn==1.6.1
datasets==3.5.0
numpy==2.1.3
scipy==1.15.3
pandas==2.2.3
joblib==1.6.0
safetensors==0.8.0
pyarrow==19.0.1
```

The isolated ALFWorld venv has Python 3.12.3, alfworld 0.4.2, textworld 1.6.2, jericho 4.1.0 and numpy 1.26.4. The safety venv has Python 3.9.7, safety-gymnasium 1.0.0, mujoco 2.3.3, gymnasium 0.28.1 and numpy 1.23.5. All three environments passed `python -m pip check`. Overcooked has a separate Python 3.10 installer in `realv2/setup/cook.sh`.

## Upstream code inventory

These are local source revisions, including existing sparse working trees. Availability of source code does not establish that an evaluation ran.

| Repository | Git commit |
|---|---|
| CharlesQ9/MaxMinRLHF | `c2d4613fd4a2676e4ab1066136061a82e7c494a1` |
| HumanCompatibleAI/overcooked_ai | `739950a079cdaed5a44fcc662efc40244c205d06` |
| liyang619/COLE-Platform | `3b27147893a1ef3974841450083ffb087726d608` |
| alshedivat/lola | `0e8b13e480d6483007549ddf1f660c2f45460fda` |
| declare-lab/MELD | `e8cedf27b5d2877e198332c957127e16eb214afe` |
| xiaowu0162/LongMemEval | `9e0b455f4ef0e2ab8f2e582289761153549043fc` |
| zhongwanjun/MemoryBank-SiliconFriend | `cf61c4196e4cfdb0f2b7a0316249fa40312dc3a9` |
| joonspk-research/generative_agents | `fe05a71d3e4ed7d10bf68aa4eda6dd995ec070f4` |
| alfworld/alfworld | `aaba6870f86c5be6a08a491f32a50b906227bc3e` |
| ysymyth/ReAct | `6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9` |
| noahshinn/reflexion | `218cf0ef1df84b05ce379dd4a8e47f17766733a0` |
| weirayao/Retroformer | `9e4f1b1a38ff399e2858eb80a85dcc3a980db673` |

The DPO baseline calls TRL's native preference loss and trainer. The other policies share the QLoRA backbone. Linear-MODPO is a uniform group-weighted DPO implementation. Safe-RLHF is a Lagrangian DPO adaptation of the [primal-dual approach](https://github.com/PKU-Alignment/safe-rlhf). The [MaxMin-RLHF](https://proceedings.mlr.press/v235/chakraborty24b.html) implementation uses Algorithm 1 with observed groups, separate Bradley-Terry rewards and a clipped on-policy PPO update. It also subtracts the same calibrated PKU cost from every stakeholder's reward. These adaptations have distinct objectives and are not upstream training runs.

## Verified inputs for the ordered series

The [panel manifest](reports/v2/panel_inputs.json) contains Git blob IDs for the raw records and tokenizer files, LFS SHA-256 values for the five model shards, archive hashes, and content hashes for both cached ranking lists. The [audit](realv2/setup/panel_audit.py) also checks every unpacked ALFWorld entry against its archive. These checks establish input integrity only.

| Input | Revision and use |
|---|---|
| [Overcooked-AI](https://github.com/HumanCompatibleAI/overcooked_ai/tree/739950a079cdaed5a44fcc662efc40244c205d06) | Source archive at the pinned Git commit above. Cleaned 2019 and 2020 human-human gameplay train and test pickles from the same tree |
| [MELD](https://github.com/declare-lab/MELD/tree/e8cedf27b5d2877e198332c957127e16eb214afe/data/MELD) | Original utterance text and emotion labels from all three CSV files |
| [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5) | Frozen NF4 model at `cc594898137f460bfe9f0759e9844b3ce807cfb5`. The stopping inputs use text only |
| [LongMemEval_M](https://huggingface.co/datasets/xiaowu0162/longmemeval/tree/2ec2a557f339b6c0369619b1ed5793734cc87533) | Original 500 questions. SHA-256 `fb5413e3b077c62927daab794836991a2fcfa61ceacab57dc679fb02daaff2d9`. The v1 official retriever cache is reused without the v1 simulator |
| [Stella V5](https://huggingface.co/NovaSearch/stella_en_1.5B_v5/tree/7817065102fd9e1b031fe874e910c01f40b2f001) | See the [Stella](reproduction/long_stella.json) and [BM25](reproduction/long_bm25.json) session retrieval manifests |
| ALFWorld | [0.4.0 games](https://github.com/alfworld/alfworld/releases/tag/0.4.0) and [0.2.2 assets](https://github.com/alfworld/alfworld/releases/tag/0.2.2). The checked set has 3,553 train, 140 valid_seen, 200 valid_train, and 134 valid_unseen games |
| Safety-Gymnasium | Native MuJoCo simulator in the isolated safety venv. The environment returns reward and physical cost separately. Only the training feedback is perturbed |

The [Overcooked installer](realv2/setup/cook.sh) completed under Python 3.10.10 with overcooked-ai 2.0.0, pandas 2.2.3, numpy 1.26.4, gymnasium 1.1.1 and opencv-python 4.11.0.86. The series loads the same pinned source directly in the ML interpreter for sharing PyTorch tensors. Its [isolated dependency path](realv2/setup/game_libraries.sh) supplies gymnasium 1.1.1, pygame 2.6.1, opencv-python-headless 4.11.0.86, ijson 3.4.0, rank-bm25 0.2.2, cloudpickle 3.1.1 and farama-notifications 0.0.4. ALFWorld and MuJoCo run in separate interpreters without this path.

The [ordered protocol](realv2/panel/README.md) identifies adaptations, budgets, estimands and checks. The official LongMemEval rubric is pinned by digest. Local Qwen judgments must be labeled as proxy QA scores. No external API calls are used for grading.

## Resumption from e8ff701

The new launcher follows 04 → 10 → 03 → 05 → 06 → 08. The old rank-8 procedure above is retired. The [61 historical aggregates](reports/v2/previous_runs.json) and final adapter hashes are provided for audit only. The rank-8 archive tree is unchanged. The [new split counts and digests](reports/v2/lcgp_splits.json) and [additional model digests](reports/v2/lcgp_assets.json) describe prepared inputs, without any new test outcomes. The new protocol requires an independent development decision per direction before locked testing. A negative development result is published as such.

## Historical BASC development through eac9987

[Round 0](reports/v2/BASC_dev_round0.json) contains all five seeds and 12 methods across the five layouts. BASC-v2 averaged 4.317 sparse reward and 1.065 drift. No-Implicit and No-Barrier had lower drift, at 1.062 and 0.977. Both checks failed. Further development was required before test access. The archive retains each decision.

## Storage and handoff

This machine has an explicit one-time cleanup request. Its [retirement check](realv2/retire.py) waits for the whole queue to exit successfully, including publication of negative findings. It requires all six matching reports and verified GitHub HEAD. Failures preserve scratch for restart. The private host inventory, backups, model states and logs stay outside Git. The host keeps a local verified checkout and private compressed records under `/root/icml-recovery/<commit>/` before deleting inventoried scratch and generated run files. Platform databases, network settings and credentials are outside this operation. After retirement, a fresh training run requires rebuilding the inputs and environments.

The [checkpoint replay](reports/v2/basc_resume.json) used the real cramped-room BC policy and training seed 42. A temporary copy stopped at episode six, reloaded the checkpoint and finished episode 24. All six final tensors, the multiplier and population state matched the uninterrupted run exactly. The original replay used the eac9987 version of the audit.

[Round 1](reports/v2/BASC_dev_round1.json) failed the inertia and barrier criteria. The third setting is recorded below. Each direction is audited against the individual seeds, declared split, ablations, stress metrics, report text, PNG metadata and SHA-256 record before publication. Re-run `python -m realv2.audit_reports` in the ML environment to inspect the checkout. Add `--complete` to require six finished reports.

The [backbone checks](realv2/setup/check_backbones.py) exercised frozen VL text features on gameplay and MELD training records, one legal Qwen-selected action and feedback in a training game, and QA generation on the training text. No benchmark endpoint is inferred from these checks.

[BASC development episodes](reports/v2/basc_dev_episodes.csv) include the official sparse score, soup count, partner work drift, layout, human proxy, response rate, training seed, seat and episode seed. [The export](realv2/setup/basc_trials.py) reconciles every layout aggregate with its twelve paired episodes per training seed. Baselines are stored once and shared across revisions. The second revision had mean reward 4.500 and mean drift 1.032. It exceeded No-Inertia on both response-rate rewards but had higher drift. The prespecified reduced design removes inertia.

- [04_BASC archive](04_BASC/results/archive_eac9987/REPORT.md) · negative dev, test locked · metrics SHA-256 `96db0d17554202d8367b1064faeae770b0c2745c8d407ada5e918cbb88b9cf81`

The final check retained implicit sensitivity and the barrier. Across all five seeds, lower drift (0.965 versus 1.013 without the barrier) came with lower sparse reward (4.160 versus 5.597). The barrier failed the joint requirement. No test configuration was frozen. The episode file includes all 6,900 recorded development evaluations across four panels. The 900 evaluations of the reduced design reuse the paired seeds and do not represent independent new tasks.

## Historical BASC two-component study and priority handoff

The [eac9987 archive](04_BASC/results/archive_eac9987/SHA256SUMS) covers the previous report, figures, metrics and logs. The old code used fixed 0.25 shaping. Inertia improved drift in round 0 and worsened it in rounds 1 and 2. The new study retires it and keeps Implicit and Barrier. The [study protocol](realv2/panel/README.md#04--basc) specifies the shared demonstration pretraining, annealed official shaping, leader updates, constrained comparison and five-game adaptation. Both human-training input blobs were checked against the pinned Overcooked tree. Simulation uses the upstream environment and scoring code. Published numerical rows contain no participant text, original records or model parameters.

Study `02cc0969427a0e1c` has one development decision. A test run requires a matching freeze, the exact development digest and a clean recheck of every condition. The [replay](04_BASC/results/archive_f218930/v2/replay.json) reloaded episode 12 and exactly reproduced the episode 72 actor, critic, optimizer, dual variable, learning trace and five subsequent deployment outcomes per proxy for seed 42 on cramped room. All 6,150 partner observations matched the upstream encoding. Each proxy updated the same network 50 times across its five games. The [publisher](realv2/panel/basc_report.py) regenerates the gate, all seven endpoints and 161 paired contrasts per split from saved observations. The [handoff](realv2/setup/resume_lc.py) verifies the published commit and private LC cache before launch. No rank-8 files are involved.

- [04_BASC archive](04_BASC/results/archive_f218930/REPORT.md) · negative dev, test locked · metrics SHA-256 `8bb2f98480b3d26571a26308293125db1894ae0779905b7c6ed3d0f1086dff87`

## Verified return to LC-NBA

The [handoff record](reports/v2/basc_lc_handoff.json) links the published BASC decision at `f218930` to LC protocol `7b0621578de53dc1`. The supervisor verified the remote branch before returning to the saved job. All 408 previously saved files matched SHA-256 before and after new work appeared. This includes the three neural evaluators, the completed 7B reference estimates and the first 32 chunks of the 3B reference calculation. Three additional chunks were verified at the time of the check. The evaluator scores in that record describe validation of the saved judges. The alignment study was still running at handoff.

## BASC follow-up after 800484b

The [f218930 archive](04_BASC/results/archive_f218930/SHA256SUMS) preserves 14 files from the original Git objects. The [analytical sign test](tests/test_basc_hvp_sign.py) passed before simulator use. The [gradient probe](04_BASC/results/v2/gradient_probe.json) contains only numerical outcomes of 1,800 training-rollout comparisons at the old joint policy. To reproduce the original ratios, use the [probe script](realv2/setup/basc_probe.py) with the f218930 training environment, original source and dev checkpoint key `02cc0969427a0e1c`. The probe checks each final actor and training trace for equality. No test data enter the calibration.

The [follow-up plan](04_BASC/PROTOCOL_followup.md) and gradient measurements were recorded in d211b6c before changing cook.py. Follow-up key `175d9a8a3a0eba5b` covers the estimator, solver, controller, sign test, initialization, protocol, measurements and pinned inputs. The primary CSV uses the BASC-v2 label for the selected dev arm. The other five arms and the four additional one-change comparisons have distinct labels. No trajectory is counted twice.

Before yielding the device, the queue saved the completed LCGP dev adapter and 48-step trace for seed 17, verified its 392 finite LoRA tensors and the three neural judge checkpoints, and preserved two completed evaluation batches. The host verified and synced 476 files in the saved LC job. The next handoff requires a published follow-up report and matching checkpoint digests. Raw answers, participant data, training state and adapter weights stay off GitHub.

- [04_BASC](04_BASC/REPORT.md) · negative dev, test locked · metrics SHA-256 `cb95c803ddb45a3f9284971f699f3452dfd89433a01339eca02b09a4edbfbfa7`

[LCGP continuation after the BASC follow-up](reports/v2/basc_lc_resume_175d9a8a.json) records the confirmed publication at `89fd370`. Seed 17 resumed evaluation of the completed 48-step adapter. The first new batch started at response index 16. All 476 saved files and the frozen LC sources still matched after 16 new responses. The receipt describes a running queue and contains no responses.

- [10_LC_NBA initial validation at 0516138](https://github.com/SelinaMai-source/idea-A-B/blob/0516138cfebbe194831206a44f4e105a43006e09/10_LC_NBA/results/metrics_v2.json) · before adding rater intervals and correcting the legacy protocol description · metrics SHA-256 `ac98b8dbd0f91b92e9ca2076792ad25cac5958eb9f516677a007bfc293ff5b15`

- [10_LC_NBA age validation at ef00bc0](https://github.com/SelinaMai-source/idea-A-B/blob/ef00bc0/10_LC_NBA/REPORT.md) · independent judge gate failed, test locked · metrics SHA-256 `0fc73850903ac49dc7e0df509f4e8d829547d6b20d13b337a51d460e670b72a2`

- [03_NG_CVaR_SI](03_NG_CVaR_SI/REPORT.md) · negative single-seed smoke, test locked · metrics SHA-256 `b9a5ba1814216c9b77130fde9045a40a53469b019b8cbed02019539eecdd6625`

## Value-based follow-up

The original age validation contains 49 G0 pairs from four people. The new [PRISM split receipt](10_LC_NBA/results/prism_values_v2.json) records 50 independent validation users in each of four survey clusters. The Qwen2.5-7B-Instruct head scored 1,400/2,117 overall (66.13%). G1 scored 331/516 (64.15%), activating the separate HelpSteer2 attribute check. PKU safety partitions are unchanged. The balanced validation result alone does not authorize a policy update.

### LC-NBA · PRISM value clusters

PRISM survey SHA-256 `076f2c9492ead60c1268a30c00f049f20a798528d62ca877eee600b12245f513`. Qwen2.5-7B-Instruct with a frozen encoder and new ranking head. Validation used 200 distinct users. Overall 66.1313% (1400/2117). G0–G3 in order were 65.2651% (357/547), 64.1473% (331/516), 68.8588% (356/517), 66.2942% (356/537). Gate passed False. [Split and judge hashes](10_LC_NBA/results/stakeholders_v2.json).

### LC-NBA · HelpSteer2 attributes

[nvidia/HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2/tree/990b2711a36180dd19d9c94b8627844866f8982a) attribute labels. No rater IDs are available. Qwen2.5-7B-Instruct with a frozen encoder and new ranking head. Validation used 771 distinct prompts. Overall 67.0954% (1252/1866). G0–G3 in order were 67.6971% (438/647), 66.8317% (405/606), 67.4931% (245/363), 65.6000% (164/250). Gate passed False. [Split and judge hashes](10_LC_NBA/results/stakeholders_v2.json).

- [05_A_DOS](05_A_DOS/REPORT.md) · negative single-seed smoke, test locked · metrics SHA-256 `aef2303e342b8565f6c86e26057778ba5593040dce598cb9bc30bbbff40531a7`

- [06_WHI_MEM](06_WHI_MEM/REPORT.md) · negative development, test locked · metrics SHA-256 `3824e84bb2c9e1c87872643de4509b026f39e12f68feb2a5ff6054dc80992aee`

## Revised development decision after 94dafa6

The original 68% overall requirement failed. On request the overall threshold was reduced to 67% after observing the validation results. All attribute thresholds remain 65%. The ranking head and counts are unchanged. HelpSteer2 agreement statistics describe ordinal labels and supply no pairwise ceiling. The smoke and test locks remain separate.

### LC-NBA · HelpSteer2 attributes

[nvidia/HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2/tree/990b2711a36180dd19d9c94b8627844866f8982a) attribute labels. No rater IDs are available. Qwen2.5-7B-Instruct with a frozen encoder and new ranking head. Validation used 771 distinct prompts. Overall 67.0954% (1252/1866). G0–G3 in order were 67.6971% (438/647), 66.8317% (405/606), 67.4931% (245/363), 65.6000% (164/250). Gate passed True. [Split and judge hashes](10_LC_NBA/results/stakeholders_v2.json).

<!-- LC_VALUE_RUN -->
- [10_LC_NBA](10_LC_NBA/REPORT.md) · Seed 17 smoke recorded, development in progress, test locked · metrics SHA-256 `323f6baea597310ce11d6bc57f077120420077235aeeea96eeda7c690bc63d38`
