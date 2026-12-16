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
