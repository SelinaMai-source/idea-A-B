# Posterior Suffix Recycling (PSR) v0

独立研究子项目。**尚未完成 baseline 优越性验证。** 当前机器无可访问CUDA GPU，Can/Square 36个主run按BLOCKED_COMPUTE记录。数学、真实环境、数据检查的实际状态见 [实验报告](reports/results.md) 和 [中文研究决策](reports/research_decision.md)。不要将toy或CPU smoke当作机器人训练成绩。

父工作区保留，目标为独立Git worktree `11.28_v0`，基础commit `3ff57d08186b7568e1af485a5cbba984f7f02657`。仅本目录和根README入口属于本任务改动。

从本目录运行。隔离Python3.10.22、Torch2.4.0；Robomimic0.4.0@7c66e7a、Robosuite1.4.1、Gym0.23.1、MuJoCo2.3.7；全部直接/传递依赖由uv.lock锁定，requirements.lock.txt为导出。macOS排除Linux-only egl-probe。未安装Kitchen/Furniture/D4RL。公开上游固定SHA见 [third_party.lock.json](third_party.lock.json)；大文件/下载缓存/环境/checkpoints均忽略。

```bash
# 新机器有uv时；本机uv位于 .bootstrap/bin/uv
uv python install 3.10.22
UV_SYSTEM_CERTS=true uv sync --locked
# 所有以下命令使用本项目自己的Python，不继承父项目环境/pytest配置。
.venv/bin/psr hardware
.venv/bin/psr fetch-upstreams
.venv/bin/psr fetch-data
.venv/bin/python -m pytest -c pyproject.toml
.venv/bin/psr math
.venv/bin/psr parity
.venv/bin/psr smoke-env
.venv/bin/python scripts/frozen_diagnostics.py
.venv/bin/psr pilot --record-blocked
.venv/bin/psr matrix --record-blocked
.venv/bin/psr summarize
```

上面是本机实际执行/验证的入口，详见results原始JSON/log。若系统使用企业CA，本机使用macOS系统证书导出到忽略的cache/cacert.pem，并设置REQUESTS_CA_BUNDLE后gdown正常工作；没有禁用TLS验证。初次系统pip证书失败、Linux EGL构建失败及后续修复保留在工程日志。新Linux GPU机应使用其系统CA。

有一张已授权兼容CUDA GPU后，顺序执行：

```bash
PSR_GPU_ID=0 bash scripts/run_single_gpu.sh
# 分步BC（每任务/家族100k steps）
.venv/bin/psr bc --task can --family flow
.venv/bin/psr bc --task can --family diffusion
.venv/bin/psr bc --task square --family flow
.venv/bin/psr bc --task square --family diffusion
.venv/bin/psr pilot --resume
# 依据六方法pilot，记录results/pilot_decision.json（全部候选、吞吐、成本、选择理由与主矩阵耗时估算）
.venv/bin/psr freeze
.venv/bin/psr matrix --resume
.venv/bin/psr summarize
```

`psr freeze`在六pilot未完整结束时拒绝冻结；当前无FROZEN.json。48h预算保存在results/worker_budget.json，BC与队列共享单GPU worker锁，训练/评估成本均计入。SIGINT/SIGTERM在安全边界存盘；恢复用完全相同配置。不要把已启动进程写成已完成训练。其他单run入口：

```bash
.venv/bin/psr run --config path/to/config.yaml --resume
.venv/bin/psr bc --task can --family flow --resume
# CPU只能验证少量实际数据BC步骤，产物隔离为*_bc_smoke_*，不能用作主矩阵初始化
.venv/bin/psr bc --task can --family flow --steps 2 --device cpu
```

`configs/main_queue.json`为固定task/seed完整六方法比较块，顺序预先平衡。每run config/manifest/environment/metrics/eval_episodes/diagnostics/status/train.log保留。核心三组共享Gaussian链，仅估计器不同；三篇论文方法始终命名adapted，有专属sampler和proxy。源文件与公式审计、core loss/gradient parity边界见 [BASELINE_AUDIT](docs/BASELINE_AUDIT.md)。方法细节见 [METHOD](docs/METHOD.md)，预算、数据划分、checkpoint选择和统计规则见 [EXPERIMENT_PROTOCOL](docs/EXPERIMENT_PROTOCOL.md)。

所有机器人缺失结果为null/空值和明确状态；不会绘制伪造零成功率曲线。主结果只使用固定预算末尾checkpoint，完整训练seed为统计单位。固定BC不包含预训练不确定性；3个RL seeds仅探索性证据。当前是否优于terminal_only/ReinFlow/FPO/DPPO均未知。

本机额外执行了真实Can的六方法工程短运行：seed199、每方法16个primitive training actions、2步BC初始化，另有terminal-only恢复/连续运行对照。使用独立`engineering_smoke`命名空间，既不是seed97 pilot，也不是主比较。重跑时使用新的attempt标签以保留历史失败：

```bash
PSR_SMOKE_ATTEMPT=4 OMP_NUM_THREADS=4 .venv/bin/python scripts/smoke_runner.py
```

恢复checkpoint包含native MuJoCo model、完整integration state和控制器/观测缓存，单份约325MB；保存在被Git忽略的checkpoints内，路径与SHA见各manifest。XML恢复曾导致细微偏差，现已保留精确native模型常量。正式机器人训练仍需要CUDA GPU，并应准备足够checkpoint磁盘；本机没有将这些大文件提交到普通Git对象。

## CPU gate v1

在子项目目录、已有锁定环境和 pinned upstream cache 下运行。GridWorld 额外依赖单独锁定，正式机器人入口不参与。

```bash
uv pip install --python .venv/bin/python -r configs/cpu_gate_v1/requirements.txt
bash scripts/run_cpu_gate.sh all
bash scripts/run_cpu_gate.sh confirm --task T1 --method guide_full --seed 91001
bash scripts/run_cpu_gate.sh run --task T1 --method global_0.15 --seed 31001 --lr .0003
bash scripts/run_cpu_gate.sh report
.venv/bin/python scripts/cpu_gate_review.py
```

阶段也可分别调用 correctness、mechanism、speed、develop、confirm、report。确认只使用冻结清单中的任务、方法和种子。相同命令恢复完整 update 保存点，且校验配置、模型、数据和归一化定义。本地 checkpoint 索引位于逐种子结果。协议、结果和判断见 [CPU gate v1 审查报告](reports/cpu_gate_v1/REVIEW_SUMMARY.md)。

## CPU gate v2

第二轮筛选和比较限定 CPU。复用锁定的 Python 环境和已校验的 v1 示教及上游缓存。缺失的两个 CPU BC 权重用同一固定数据、种子和预算生成。冻结设置、两套 baseline 协议和实际计时见 [v2 审查摘要](reports/cpu_gate_v2/REVIEW_SUMMARY.md)。

```bash
# 在 posterior_suffix_recycling 子项目目录运行
bash scripts/run_cpu_gate_v2.sh all
bash scripts/run_cpu_gate_v2.sh resume
bash scripts/run_cpu_gate_v2.sh correctness
bash scripts/run_cpu_gate_v2.sh component shared_full
bash scripts/run_cpu_gate_v2.sh run --task T1 --method global_1 --seed 32001 --lr .0003 --budget 8192
bash scripts/run_cpu_gate_v2.sh report
bash scripts/run_cpu_gate_v2.sh figures
```

相同的单次运行命令重复执行可续跑未完成 checkpoint。省略 `component` 子命令的组件名可重跑整组机制。使用 `develop` 可仅运行开发筛选、有限组合、吞吐与冻结。单次诊断使用独立的 `single` run ID。正式队列以 [冻结清单](results/cpu_gate_v2/protocol_lock.json) 为准。正式运行在评估边界和安全中止时保存状态，锁内比较按指纹复用结果。

[数学定义](docs/CPU_GATE_V2_THEORY.md) · [实验协议](docs/CPU_GATE_V2_PROTOCOL.md) · [基线审计](docs/CPU_GATE_V2_BASELINES.md) · [正式结果](reports/cpu_gate_v2/RESULTS.md)

## CPU gate v3

v3 在独立的结果和 checkpoint 路径中运行。P0 校验 KL、Fisher、oracle gate 与执行选择。P1 用新的 contextual Gaussian 和短时序任务做解析目标学习。P2 保留 T1 与 T2 并加入 Gymnasium Pendulum-v1。T1 的各训练 seed 有独立 BC 数据和 checkpoint，同 seed 的同家族方法共享该 checkpoint。

```bash
# 从 posterior_suffix_recycling 子项目目录运行
uv sync --locked
uv pip install --python .venv/bin/python -r configs/cpu_gate_v1/requirements.txt
.venv/bin/psr fetch-upstreams
.venv/bin/python scripts/fetch_cpu_gate_v3_upstreams.py
bash scripts/run_cpu_gate_v3.sh verify
bash scripts/run_cpu_gate_v3.sh develop
bash scripts/run_cpu_gate_v3.sh confirm
bash scripts/run_cpu_gate_v3.sh report
```

`verify` 执行解析检查、上游 parity 与测试。继承的 Gymnasium 0.29.1 依赖位于 `configs/cpu_gate_v1/requirements.txt`。`develop` 运行筛选和吞吐探针，生成正式 `protocol_lock.json`。`confirm` 核对冻结内容后运行等交互和真实等时间实验。中止后以相同命令在原机器恢复完整 update checkpoint。最后执行 `report`，从保存的逐运行数据重建统计、曲线、独立结论及失败清单。

[审查摘要](reports/cpu_gate_v3/REVIEW_SUMMARY.md) · [理论与假设](reports/cpu_gate_v3/THEORY_AND_ASSUMPTIONS.md) · [完整结果](reports/cpu_gate_v3/RESULTS.md) · [条件性机器人计划](reports/cpu_gate_v3/GPU_PILOT_PLAN.md)

## CPU gate v3.1

v3.1 在固定旧策略下分离 A 的 Fisher、约束和实际步长。A 的神经校准只改 critic 协议和预先列出的半径。E 沿用固定 T2 对照，独立重训等交互与 60 秒矩阵。Pendulum 先由标准 Gaussian PPO 检查最低学习门槛。

从本目录运行，先按本 README 安装项目和 CPU 环境依赖。SB3 的额外依赖仅安装到 v3.1 的本地缓存。

```bash
uv pip install --python .venv/bin/python --target cache/cpu_gate_v3_1/dependencies --no-deps -r configs/cpu_gate_v3_1/pendulum_requirements.txt
bash scripts/run_cpu_gate_v3_1.sh verify
bash scripts/run_cpu_gate_v3_1.sh profile
bash scripts/run_cpu_gate_v3_1.sh develop
bash scripts/run_cpu_gate_v3_1.sh confirm
bash scripts/run_cpu_gate_v3_1.sh report
```

`develop` 复用指纹一致的吞吐探针，运行原因分离与 A/Pendulum 开发，随后冻结 E 与可能晋级的 A 配置。`confirm` 核对冻结指纹，再用独立种子运行等交互矩阵，固定 60 秒的队列由一个 worker 独占。T1/T2 运行可从完整更新状态恢复。SB3 正对照按完整 seed 复用结果。或可从已有逐运行数据重建报告。

[审查摘要](reports/cpu_gate_v3_1/REVIEW_SUMMARY.md) · [机制分离](reports/cpu_gate_v3_1/MECHANISM_SEPARATION.md) · [研究决策](reports/cpu_gate_v3_1/RESEARCH_DECISION.md) · [实验进展](reports/EXPERIMENT_PROGRESS.md)

## Core v4

独立复核保留在 v3.1。本轮分别实现固定执行前缀搬运、reactive interruption 和付费多组 replay 选择。三者有各自的随机数、任务、预算与原始轨迹。T1/T2 只作开发证据。留出确认按完整训练种子配对，固定时间独占 worker。

```bash
bash scripts/run_core_v4.sh verify
bash scripts/run_core_v4.sh develop
bash scripts/run_core_v4.sh confirm
.venv/bin/python scripts/audit_core_v4_sources.py
bash scripts/run_core_v4.sh report
.venv/bin/python scripts/verify_core_v4_results.py
```

`develop` 先执行已注册 profile。也可先单独运行 `bash scripts/run_core_v4.sh profile`。已完成指纹配置复用。正式确认重新训练缺失的完整配置。在另一个环境复验时，可用独立工作副本避免复用原机器结果。每条 raw run 保留方法、训练与评估种子、计时和结果。R2/R3 的详细事件以 gzip JSON 保存。

[研究叙事](reports/RESEARCH_STORYLINE.md) · [决策](reports/core_v4/CORE_V4_DECISION.md) · [实测结果](reports/core_v4/RESULTS.md) · [假设登记](reports/core_v4/hypothesis_registry.md)

R2 固定 K 标签修正及原始失败记录见 [执行记录](results/core_v4/EXECUTION_NOTES.md)。全体逐 seed 结果在仓库内。超出发布规模的逐事件时间数据保留在本地归档，并有完整的 [SHA-256 文件索引](results/core_v4/trace_storage.json)。

## Core v5

在 `11.28_v0` 的 `087e417` 基准上独立实现付费有限更新数据选择。CPU 运行覆盖三个官方 LIBERO-Goal 任务的共享 BC-RNN、真实闭环 reset 与成本诊断。新增结果含历史归因、单训练 seed 的机器人开发结果和运行指纹。

```bash
bash scripts/run_core_v5_cpu.sh cpu
bash scripts/run_core_v5_cpu.sh verify
bash scripts/run_core_v5_cpu.sh cpu-mechanism
bash scripts/run_core_v5_single_gpu.sh --profile-only
```

首次使用需先安装锁定依赖和下载三份示教。 [准备与运行协议](reports/core_v5/PROTOCOL.md) · [研究决策](reports/core_v5/DECISION.md) · [结果指纹](results/core_v5/DELIVERY_MANIFEST.json)

## Core v6

在原 core_v5 结果旁加入独立的 R0 机器人比较、R1 重要性采样和 R2 平衡 minibatch 筛查。CPU runner 依次执行 profile、决策与数学检查、LIBERO 学习器校准、Oracle 和付费 R0 开发比较。默认总预算 2 小时。单卡 runner 以 Oracle 与 CUDA 为前置条件。沿用 core_v5 已锁定的官方数据及隔离环境。

```bash
bash scripts/run_core_v6_cpu.sh cpu
.venv/bin/python -m psr.core_v6.audit
bash scripts/run_core_v6_single_gpu.sh
bash scripts/run_core_v6_cpu.sh summarize
```

[协议](reports/core_v6/PROTOCOL.md) · [决定](reports/core_v6/DECISION.md) · [证据与运行源码索引](results/core_v6/DELIVERY_INDEX.json)
