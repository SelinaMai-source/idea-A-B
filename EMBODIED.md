# 具身交互单卡实验

[汇总与证据](SUMMARY_REPORT_v0.md) · [运行入口](run_pipeline.py) · [统计协议](embodied_shared/experiment.py)

## 环境和数据

工作目录固定为 `/root/autodl-tmp/workdir`。保留原仓库的研究内容和依赖说明。以下安装命令适用于已有 Python 3.12、PyTorch 2.5.1+cu124、torchvision 0.20.1+cu124 和系统 libarchive 的 Linux 主机。虚拟环境复用该主机的 CUDA 基础包。依赖与缓存位置由环境脚本统一指定。

```bash
cd /root/autodl-tmp/workdir
mkdir -p ../{tmp,cache,logs,datasets,models}
source embodied_env.sh
test -e ../.venv/bin/activate || python -m venv --system-site-packages ../.venv
source embodied_env.sh
python -m pip install -r embodied_requirements.txt
python -m embodied_shared.data fetch
python -m embodied_shared.data audit
```

冻结模型为 [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5)，使用 NF4 双重量化与 BF16。模型以文本输入运行，缓存最后隐藏态、候选字母归一化概率和需要时的短推理输出。低秩适配仅作用于决策投影，每次更新后重新计算受影响的策略输出。不会复用更新前的策略概率。未运行视频、音频、完整三维模拟或基座参数训练。

[MELD](https://github.com/declare-lab/MELD/tree/master/data/MELD) 采用公开训练、开发、测试 CSV 的连续前缀，保持话轮顺序。相同短句可以出现在不同对话中。每个划分的对话标识局部有效。[ALFRED](https://github.com/askforalfred/alfred/tree/master/data) 采用 JSON 2.1.0 的首条人工标注。按轨迹隔离并去除跨划分相同的规范化任务指令。训练、验证和留出分别取 train、valid_seen 和 valid_unseen。公开测试集没有所需标注。特征提取可以预先缓存全部划分，目标标签不进入模型提示。盲测门约束评分和选择。受控撤回、冲突及模拟行为的构造见各方向 README。

本次校验使用 SHA-256 核对模型分片及公开输入，模型配置使用 Git 对象摘要。实际下载可从已校验的本地分片恢复。用新主机复跑时，下载或重新推理可能产生不同的缓存摘要。先在独立实验副本中归档已提交的 results 目录，再建立相同名称的空目录。保留原始记录，已查看过的留出集不能用于新的调参研究。

## 后台执行和恢复

```bash
cd /root/autodl-tmp/workdir
source embodied_env.sh
./launch_embodied.sh
cat ../logs/pipeline.pid ../logs/pipeline.status
tail -n 40 ../logs/pipeline.log
```

脚本使用 nohup 和独立会话，标准输入断开，输出追加到根目录内的日志。重复启动由文件锁拒绝。中断后再次执行相同启动命令即可恢复。仅恢复单个方向可用 `./launch_embodied.sh --only 09_DE_TTA`。验证使用前台短命令。运行期间避免修改代码、输入和配置。

- 按 T1、T2、T3 顺序一次只运行一个方向。冻结推理在独立进程中运行，进程退出前回收缓存，主进程检查方向前后可用显存。显存不足时依次缩小批量、启用检查点和缩短输入。冻结推理没有反向图，梯度检查点在该阶段通常不能节约显存。
- 推理以提示、语料、模型版本构造缓存键，按批保存原子检查点。在线更新或训练中若出现中断，从当前未完成的方法和种子开头重放。已完成种子和已写入的特征批次跳过。断点粒度不包含单个训练步或单帧。
- `run_manifest.json` 记录代码、配置、缓存、版本和显存。运行期间记录当前任务。每个完成的种子写入 `seeds.json`。两个版本分别从初始配置开始，按预设顺序选择不超过两轮调整，第一次达标即锁定。所有版本的选择共同写入 `lock.json` 后才允许留出评分。诊断失败或验证耗尽时保持缺失。输入签名不一致时拒绝串用记录。
- 所有方向共享种子 42、123 和 2026。正式基线使用同一批任务、配对扰动和外部交互预算。各算法内部计算量不同，例如锐度更新需额外前向。没有严格相同的浮点运算量或时长。方法按附件中的核心机制进行工程适配，详见各 README，不能当作论文原始性能复现。
- 主指标方向统一为正差表示改善。报告样本标准差与自由度 2 的 95% 双侧配对 t 区间。诊断按三个种子的预设退化方向判定。正式通过还要求每个种子超过每个基线，所有区间下界严格为正并满足硬约束。原式和修正版分别判定。小样本和共享语料限制外推。
- 结果摘要、图表、消融对比和逐轮记录由 `metrics.json` 生成。所有缺失比较保持空值或不生成对应行。理论文档由独立推导和反例组成。定量结果没有用于反推理论前提。

## 审计

```bash
source embodied_env.sh
python -m pytest -q [01]*_*/tests embodied_shared/tests
python run_pipeline.py --report-only
python run_pipeline.py --verify
```

`--verify` 可直接核验已提交的输出，无需下载模型。检查源文件摘要、逐种子原始记录、配置锁、失效诊断、均值、标准差、成对区间、约束、文档内容与图像字节。PNG 的字节级复核要求一致的 Matplotlib、字体及渲染依赖。测试夹具只验证数值和接口，不能作实验数据。检查原始语料划分的测试需要本地公开数据。

若访问数据或依赖失败，启动器以非零退出保留故障与断点。先核验资源并重试。仅在确实不可获得时才能归类为 BLOCKED。临时网络错误不会转成实验结论。

## 旧目录兼容性

GitHub 的树写入接口拒绝旧版 Qwen2.5-0.5B-Instruct 模型目录中的两个 `.gitattributes` 符号链接。此分支将这两个失效链接按普通文本保存，Git 文件内容摘要及相对目标字符串保持不变。其余旧模型链接、研究代码、数据清单和报告保持原样。默认分支未修改。
