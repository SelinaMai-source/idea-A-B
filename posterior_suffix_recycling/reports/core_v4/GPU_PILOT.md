# 单 GPU 准备

GPU 训练和真实机器人验证默认 NOT_RUN。只有 [决策](CORE_V4_DECISION.md) 给出 GPU_PILOT_READY 且有相应任务/策略实现时，才建立具体运行行。当前的小环境协议没有复用机器人 checkpoint。GPU 配置只记录资源和路线准入条件。

## 应记录的资源

- 单卡，优先 state RoboMimic Can，之后 Square。
- 检查固定 Robomimic/MuJoCo 依赖，维持统一状态和动作归一化。按 3 个独立种子配对，保存数据、BC 和评价池 hashes。
- R1 要求共同小策略 H8/K2，另设 H=K 的机制负对照。v3 的 H4 checkpoint 不能用作仅一侧 H8 初始化。
- R2 保持共同 frozen backbone，训练 continue/replan critic，计每个重规划的实际 NFE。
- R3 固定小池、入口 reset 能力和探针费用。无法合法重置的环境需另定可用信息。
- 实测 CUDA allocated/reserved、每在线秒交互、生成调用和训练到 checkpoint 的墙钟。单卡批次/预算在后续 probe 后冻结。

现有可运行的准备检查如下，作为依赖和基线资源检查。

```bash
uv sync --locked
.venv/bin/psr fetch-upstreams
.venv/bin/psr fetch-data
.venv/bin/python -m psr.cpu_gate_v3.robot_pilot inspect --task can
```

v3 inspect 只验证旧 H4 网络和环境配置入口。core_v4 的 smoke、三 seed pilot 和完整命令随满足门槛的方法配置启用。它们保持 NOT_RUN，并且没有将 CPU toy 数据填入机器人结果。 [现有依赖说明](../cpu_gate_v3/GPU_PILOT_PLAN.md)
