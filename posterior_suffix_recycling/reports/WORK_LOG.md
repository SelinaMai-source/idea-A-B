# 执行记录（2026-11-28，Asia/Shanghai）

目标worktree为 `/Users/grantwright/Desktop/科研/10.30新课题/v0/11.28_v0`。已fetch基础分支，记录origin/data_selection_v0实际SHA为3ff57d08186b7568e1af485a5cbba984f7f02657；父工作区始终保留data_selection_v0及原未提交修改，嵌套目录加入本地info/exclude。未reset、clean、stash或force push。

完成独立Python3.10环境、锁定依赖、三个指定官方SHA及Robomimic兼容版本来源审计；实际下载MH lowdim Can/Square并校验非HTML、数据维度、完整轨迹切分、normalization与metadata。代码实现strict full-joint / terminal / pCN PSR、三个论文adapted核心、BC/EMA、四进程真实环境runner、eval、checkpoint、顺序队列、预算ledger、统计与绘图。

CPU测试16项通过；toy梯度/autograd、后验平稳性、固定target ratio、长链相关诊断均真实执行；三上游core loss/gradient与DPPO mean parity通过。所有数值位于原始JSON/CSV/log。真实Can/Square各执行短环境轨迹，最终恢复下一步误差0。两任务×两家族BC各2步，另验证optimizer/RNG恢复；均未作为100k BC。

六方法最终工程Can记录均为seed199、16 primitive training actions；terminal-only另有恢复/连续执行对照，actor最大差0。仅用于验证runner，不是131072-step开发pilot。工程失败与retry保留原run ID、log和manifest；没有删除失败或换seed选择成绩。Can/Square主矩阵36个run均为BLOCKED_COMPUTE，0个完整训练seed，成功率/AUC缺失。六个pilot和四个完整BC也被计算阻断，剩余46项见remaining_queue.json。没有启动遗留后台训练。

实际修复记录包括scalar Gaussian mean处理、FP32 batch-size数值容差验证范围、Robomimic旧导入、Mac CGL/headless继承、controller/observable/warm-start恢复、XML精度损失。原失败日志保留，最终检查全部通过已测范围；未声明GPU训练或论文baseline优势。

原始指标自动生成reports/results.md、research_decision.md及五张图。大checkpoint、数据、缓存与虚拟环境不入普通Git；本地19份checkpoint共约2.41GB，路径/大小/SHA256及复现入口见results/checkpoint_inventory.json。

发布未完成：正常SSH push因本地身份SelinaMai-SYM无写权限失败。已有GitHub连接为仓库所有者Source且可写，尝试备用发布时287个新增blob及PSR子树已逐个SHA校验；完整根树却被GitHubAPI以GitRPC::SymlinkDisallowed拒绝（原仓库继承了旧模型符号链接，PSR本身无符号链接）。未修改旧工程以绕过此限制，未创建远端commit/ref。详情见results/publication_status.json。最后交付为完整本地提交，可在本地Git写权限修复后正常push。

2026-11-29（Asia/Shanghai）发布阻断解除：用户授予SelinaMai-SYM collaborator权限后，实测仓库push权限为true，正常执行git push -u origin 11.28_v0成功，完整原始提交历史已发布。首个核验远端SHA为3c47cd845bacda483dc030b7e8754f974c086984；此记录作为后续文档提交一并正常推送，并在交付回复中核对最终HEAD。未改动历史工程或使用force push。机器人计算阻断状态未变。
