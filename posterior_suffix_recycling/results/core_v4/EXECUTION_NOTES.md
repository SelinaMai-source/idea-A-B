# Core v4 执行记录

从已推送的 v3.1 提交 `4d9118845d3dff7da16949c41ee2d71e33f70924` 开始。另行 fetch 并核对了同一分支，左右差异 0/0。v3.1 的代码、结果与报告均留在独立命名空间。

`protocol_lock.json` 在 profile 之前，`confirmation_lock.json` 在正式确认之前。开发矩阵的选择只使用开发评价池。profile 中有留出结构的小吞吐探针，使用 35201 且不输入选择。R1 时间预算 5 秒，R2/R3 各 3 秒。它们刻画本地小任务的在线吞吐和学习，评估与端到端耗时单列。

## 固定 K 分派修正

第一次 R2 确认发现 `best_fixed` 的曲线等于一步 Q。原分派识别了开发的 `fixed_1` 等标签，正式标签则落入默认的一步学习器。修正以后，以冻结的 `fixed_k` 决定执行、采集和更新分支。该修正独立锁定，原两份协议、入选方法、种子、预算和每种子随机顺序全部保持。R2 的 80 个等交互和 80 个等时间配置整组重跑。R1/R3 和开发原始结果按原源码指纹引用。新数据使用修复后的真实源码指纹。

原 R2 的 160 个逐 seed 文件在 `superseded_fixed_dispatch`，完整原事件在 `cache/core_v4/superseded_fixed_dispatch`。冻结后未经分派影响的 R2 等交互曲线用于重跑一致性验收。原记录不进入新统计。 [修正锁](dispatch_repair_lock.json) · [原事件索引](superseded_fixed_dispatch/event_index.json)

## 事件档案

仓库含逐 seed 原始回报、所有曲线和费用、全体等交互事件、R3 的资源明细，以及 95001 的三条代表性 R2 时间事件。其余完整 R2 时间事件只移动到 `cache/core_v4/full_traces`，保留 SHA-256 和文件大小。重新生成报表需要所有逐 seed 文件。完整 propensity 审核可从本地档案取得每个时间组的完整轨迹。 [文件索引](trace_storage.json)

R3 的成本单位为一次 SGD、一次 clone SGD、一次探针步和一次重置各一单位。开发的一步终端影响对照按完整三阶段向前探针预算收费。结构覆盖等直接方法可把少花的 probe 预算用于额外 SGD。相同探针预算的比较另保留。实际在线秒是第二个评价轴。

## 最终复核

全套 pytest 49 项通过。独立脚本重算 80 项 配对均值、区间和 Holm，核对 230 个正式时间顺序与截止点，复查 70 个未受分派影响的 R2 等交互曲线。检查全部等交互 R2 训练轨迹和每个时间运行均匀间隔的 16 个完整 episode。分派修正后的边际 propensity 最大绝对复算误差为 4.44e-16。对 55,020 个 R3 合格 allocated rounds 枚举检验替代目标，并核对更新、clone、探针步和重置账本。 [独立验证](independent_verification.json) · [测试输出](pytest.log)
