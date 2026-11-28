# CPU gate v1 执行记录

本地与远端基础均为 bfec807897605c975327b846332dad1968024edc。预登记协议在机制测量前写定。先执行一次 toy、线性解析、core parity 与代表性完整 update 探针。T1 双 BC 各 1000 步。两个非线性参考使用相同外层种子独立于训练种子。既有测试脚本使用自己的 4 线程设置，学习和主要机制阶段使用 1 线程。

早期准备命令在项目目录内运行，相关输出按阶段保留。后续规范入口可复现相同阶段。以下是早期实际命令的等价记录，环境变量均为 CPU，Torch 线程数在调用函数前设置为 1。外部校验脚本使用其既有 4 线程设置。

```bash
.venv/bin/python scripts/parity.py --output results/cpu_gate_v1/parity.json
.venv/bin/python scripts/math_validation.py --output-dir results/cpu_gate_v1
.venv/bin/python -c 'import torch; torch.set_num_threads(1); from psr.cpu_gate.linear import execute; execute()'
.venv/bin/python -c 'import torch; torch.set_num_threads(1); from psr.cpu_gate.learn import train_bc; train_bc()'
.venv/bin/python -c 'import torch; torch.set_num_threads(1); from psr.cpu_gate.nonlinear import execute; execute()'
.venv/bin/python -c 'import torch,time; torch.set_num_threads(1); from psr.cpu_gate.cli import correctness,speed; correctness(); speed(time.time()+1200)'
bash scripts/run_cpu_gate.sh develop
bash scripts/run_cpu_gate.sh confirm
bash scripts/run_cpu_gate.sh report
.venv/bin/python scripts/cpu_gate_review.py
```

早期 T2 throughput 记录包含原始 GridWorld 构造开销。开发观测到重复构造奖励图为主要开销后，在严格组一个 update 边界暂停，记录中断的 run 和 checkpoint 再以相同 seed 及预算重开该未完成 run；已完整的两组 FPO run 保留。缓存图与原图逐元素一致，19 个 reset seed 的 transition 逐步一致，独立同策略的 32 个评估 episode 汇总一致；优化后再次验证非零状态恢复。开发暂停初始通用异常显示 TimeoutError，人工事件复核为有意中断，失败表按实际原因记为 INTERRUPTED，原 trace 保留。确认开始前完成这些变动，并冻结源文件和配置哈希。

结果 JSON/CSV 仅保存轻量记录。本地 checkpoints/cpu_gate_v1 保留模型/优化器状态、RNG、环境状态与逐 update progress。相同任务、方法、seed 和 lr 用相同命令恢复，每次恢复核对 provenance。时间表包含早期独立阶段测量加上中断、开发和确认的 scheduler 实际墙钟，报告不把测前安装和开发文字编辑混入实验成本。
