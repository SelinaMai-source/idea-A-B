# FQL 在 OGBench Cube 上的三组实验

本目录根据文字说明重建了 `icml27_gpu_runner.py`。没有取得原 Canvas 脚本、Reacher 逐种子日志或模型权重。下面列出的实现细节和默认值用于固定本次实验，不能当作原作者的实现或历史数据的复现。

- [CPU 流程测试](smoke/smoke.md)和[原始记录](smoke/smoke.json)只验证程序能运行。每个种子离线 10 步，每代在线 5 步，用两层 32 单元网络，评估只走 8 步。
- 正式结果文件名为 `icml27_gpu_results.json` 和 `icml27_gpu_report.md`。仅当训练、评估和完整性检查全部成功后才生成。运行过程中的进度和模型保存在 `checkpoints/`。
- 任务仅覆盖 `cube-single-play-singletask-task1-v0`。漂移与候选选择噪声是附加实验条件。不能将结果外推到其他 OGBench 任务。

## 环境与运行

在本目录下运行。使用 Linux、Python 3.12、NVIDIA GPU 和 EGL。参考骨干为 [seohongpark/fql 固定版本](https://github.com/seohongpark/fql/tree/e8cd16eb490332924dfa2492097219f181765933)。脚本直接导入该仓库的 `agents.fql` 和 `agents.sac`，无需安装 D4RL 或连接 wandb。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
git clone https://github.com/seohongpark/fql.git fql
git -C fql checkout --detach e8cd16eb490332924dfa2492097219f181765933
python -m pip install -r requirements.txt "jax[cuda12]==0.4.35"
export FQL_REPO_DIR="$PWD/fql" MUJOCO_GL=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python -u icml27_gpu_runner.py --env_name cube-single-play-singletask-task1-v0 \
  --seeds 42 123 2026 --offline_steps 200000 --n_gens 5
```

若已安装兼容的 CUDA 12 和 cuDNN 9，可使用 `jax[cuda12-local]==0.4.35`。数据默认下载到 `~/.ogbench/data`，可设置 `OGBENCH_DATASET_DIR`。第一次运行会核验 OGBench 1.1.0 的训练集和验证集 SHA-256。训练仅使用 100 万条训练转移，动作按官方处理裁剪。每个种子的所有 FQL 方法从同一个离线检查点分叉。RLPD 按上游 SAC 示例从头在线训练，离线样本参与回放。

同一命令、版本、设备和目录下可续跑，每 10,000 个离线更新保存一次检查点，每种方法完成后保存结果。中途退出会重跑未完成的方法。可以用 `--output_dir` 指定新的运行目录。训练与评估时长取决于机器和任务成功率。

## 实验约定

以下是原说明没有完整指定、在重建时选用的设置。

- 沿用官方 FQL 的 4×512 网络、批量 256、10 步流积分、学习率 0.0003 和该任务的蒸馏系数 300。每代采集 1,000 个在线转移并进行 1,000 次更新。每代开始重置环境，在线回放跨代保留。仅真正终止时关闭回报自举。
- 每代评估 10 回合，最多 200 步。相同种子和代次的各方法共享评估环境种子与动作噪声流。固定 OGBench 重置过程中内部采样所用的动作空间随机种子。候选选择、训练、最终评估采用不同的随机流。
- 逐回合报告原始环境回报、是否曾成功，以及相邻动作差的逐维均方值在回合内的均值。首步不计入抖动，只有一步时记为零。各回合等权，统计检验以训练种子为配对单位。
- 对照方法和超参数未根据测出的回报筛选。三种子双侧配对符号翻转检验的最小 p 值为 0.25，无法支持 0.05 水平的显著性主张。

### 动力学漂移与 SNR

第 1 至 5 代把方块质量和转动惯量乘以原值的 1、1.5、1.5、0.7、0.7 倍。训练环境与评估环境同步变化，离线数据固定。这是 MuJoCo 模拟器中的真实参数修改。

| 方法 | 回放 | 更新 |
| --- | --- | --- |
| FQL-Online | 离线与在线并集均匀 | 官方 FQL |
| RLPD-Balanced | 离线、在线各半 | 上游 SAC |
| FQL-Balanced | 离线、在线各半 | 官方 FQL |
| SNR-Only | 离线、在线各半 | 缩放一步策略更新 |
| SNR-Decay-RSI | 离线一半，在线一半按年龄指数衰减 | 同上 |

对相同状态和高斯噪声，用双 Q 均值计算一步策略相对 BC 流策略的优势 Δ。把一步策略的 Adam 参数位移乘以 `clip(mean(Δ) / (std(Δ) + 1e-6), 0.05, 1)`。其他模块和 Adam 矩照常更新。该系数与 FQL 的蒸馏系数 alpha 分开。在线年龄以转移数计，抽样概率正比于 `2^(-age/500)`。

### 五分支候选选择

等权、Greedy 和 SSOR 分别使用各自上一代策略收集数据。每代从父模型分叉五条，用独立批次各更新 200 次，回放中离线与在线各半。每分支用相同的 6 个选择回合，选择回报添加独立高斯噪声，标准差 5。评估回报不加噪。选择回合是额外的模拟器交互，比较计算预算时应单列。

SSOR 去掉共同回报分量，在四维正交对比空间对协方差做 OAS 收缩，按逆特征值调整平均优势，再将正部归一化。等权和 Greedy 分别取均匀权重和最大均值分支。各方法用相同权重混合候选模型、目标网络和 Adam 矩。JSON 保留原始与加噪选择矩阵、每代权重。

### 执行代价与流引导

稳态 FQL-Online 也用作该组基线。Action-Penalty-FQL 在训练批次的奖励中扣除 `0.1 * ||a||²`，评估仍用环境奖励。各引导方法作用于在线采集和评估的 BC 流，FQL 内部训练目标保持原样。Euler 每步加入 `strength * w_i * ∇a J`，默认强度 0.1，在裁剪到动作范围的当前隐变量处计算梯度。

- Uniform-Q-Steering 使用等权和纯 Q 目标。
- Uniform-Cost-Steering 和 ECS-Steering-RSI 使用同一目标 `J = mean(Q) - 0.1 * ||a - a_prev||²`，回合首步的前动作取零。
- 前者使用等权，后者使用左端点网格 `t_i=i/10`，将 `sinh(3*(1-t_i))` 除以离散均值。两种调度的系数预算相等，实际梯度冲量随轨迹而变。

## 验证和重新汇总

```bash
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" python -m unittest discover -v
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" python icml27_gpu_runner.py --smoke --output_dir /tmp/fql-check
python report.py icml27_gpu_results.json --out icml27_gpu_report.md
```

报告生成前会检查种子、方法、代次、数值有效性和完整标记。冒烟文件与正式输出分开，冒烟报告跳过假设检验。
