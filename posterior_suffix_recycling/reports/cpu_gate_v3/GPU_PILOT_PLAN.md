# 条件性 GPU pilot 计划

Can 在前，Square 在后。使用 RoboMimic state observations、Panda、稀疏奖励与固定 observation key 顺序。项目锁使用 Python 3.10、Torch 2.4、固定 Robomimic commit、Robosuite 1.4.1 和 MuJoCo 2.3.7。数据来自固定 DPPO MH lowdim 下载入口。NPZ 状态和动作已按上游 min/max 归一化，评价使用同 archive 的 normalization.npz。U-Net 需要共同重新 BC。 [机器人配置草案](../../configs/cpu_gate_v3/robot_pilot.json) · [依赖锁](../../uv.lock)

小型 U-Net 使用 H4/K2 与 32/64 通道，参数量 **52,119**。CPU inspect 已验证 batch 输出和反向。2–8 GiB 为排任务的初估区间。峰值 allocated/reserved、吞吐与总耗时由后续 CUDA probe 确认。探针使用真实状态环境和实际 trust-region 更新，预热结果单列于正式测量范围之外。

每个配对 seed 草案为 131,072 primitive steps 与另从 BC 开始的 1,800 秒训练预算。配对包括可部署 A3、同候选 A2、便宜 A1、terminal、global_1 和 FPO。不同论文 sampler 的必要差异保留，记录初始 success、return、固定末尾、评估、总耗时和完整 BC 成本。CUDA probe 后统一冻结预算。Oracle 作为 CPU 校准。

## CPU 晋级后的第一个动作

在项目目录准备依赖、数据、独立 U-Net BC 并探测 GPU。正式机器人学习的调度需依据探针冻结。当前 probe 使用 shared rank8 后验，校准 observation 独立取自训练示教窗口。该路径已做 CPU 张量检查，CUDA 兼容性、吞吐和显存需实测。

    uv sync --locked
    .venv/bin/psr fetch-upstreams
    .venv/bin/psr fetch-data
    .venv/bin/python -m psr.cpu_gate_v3.robot_pilot inspect --task can
    .venv/bin/python -m psr.cpu_gate_v3.robot_pilot bc --task can --device cuda:0
    .venv/bin/python -m psr.cpu_gate_v3.robot_pilot initial --task can --device cuda:0
    .venv/bin/python -m psr.cpu_gate_v3.robot_pilot probe --task can --device cuda:0 --iterations 3

Square 使用相同命令并替换任务。BC 输出训练到 checkpoint 写出的墙钟。初始评价以同一组 128 个种子分别测量严格 Gaussian sampler 和 FPO sampler 的成功率与回报，评价秒数单列。 [DPPO MH lowdim 数据及归一化入口](../../scripts/fetch_data.py)

## 适用论文复现

最接近的已公开 native 机器人对照为 DoobPPO diffusion。上游 RoboMimic 子项目用独立环境。首次运行按作者配置下载原文 BC 与归一化统计。依照 pin 安装 Python 3.8、CUDA 12.1、Torch 2.4.1、Robomimic 0.3.0、Robosuite 1.4.1、MuJoCo 3.1.6。原文调过 Can/Square diffusion 路线。上游 flow DoobGRPO 的机器人配置标为未经调优。

    git clone https://github.com/MaojiangSu/DoobPO.git
    git -C DoobPO checkout --detach 0aad6d872c4b3787d7e067467751108825743c44
    cd DoobPO/robomimic_exp
    python script/run.py --config-dir=cfg/robomimic/finetune/can --config-name=ft_doobpo_diffusion_mlp device=cuda:0 +sim_device=cuda:0 seed=42 wandb=null

Square 使用作者对应的原配置。区分 native 和适配协议的评价起点、预训练及归一化。 [DoobPO 原始说明](https://github.com/MaojiangSu/DoobPO/blob/0aad6d872c4b3787d7e067467751108825743c44/robomimic_exp/README.md)
