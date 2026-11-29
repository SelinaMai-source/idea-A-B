# CPU gate v2 执行记录

第一批预备开发在论文适配设定复核时停止。上游 FPO GridWorld 同时衰减 actor 与 critic LR，因此论文协议对 FPO 保留该设置，机制协议使用共同的固定 critic LR。预备数据保存在 [preprotocol_runs](preprotocol_runs/)。正式开发从新的训练源指纹开始，历史记录独立于本轮的筛选、协议冻结和确认。

正式矩阵开始由一个单线程 worker 执行。在安全 update 边界保存状态后，固定交互的后续任务用三个单线程 worker 续跑。相同指纹的已完成运行复用。校准时间预算和正式等时间阶段使用一个独占训练 worker。

per-run 的 Git HEAD 表示实验工作树的基础提交，执行脚本和训练源的字节散列写入各运行及冻结配置。BC 对照先检查训练、验证数据哈希和 checkpoint 哈希。正式训练全程 CPU。

确认、等时间、开发和 H/K 结果分别由 stage 字段区分。配对推断以独立训练 seed 为观测单位。T2 最终评估使用预先指定的 128 episodes，训练阶段其余评估使用同一独立池的前 64 episodes。峰值 RSS 为进程的累计高水位，worker 重用时可能包含此前运行。
