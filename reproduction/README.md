# 12.12_v1 复现操作

[论文与实测](../REPRODUCTION_REPORT.md) · [验收清单](manifest.json) · [作者仓库](sources.json) · [各方向设计](experiments.yaml)

## 单卡执行

从当前主机的既有环境启动。每次只运行一条实验命令。启动器在拿到全局锁后返回 PID。等待状态文件记录 `exit 0` 再启动下一个任务。直接查看日志可以读进度。

```bash
cd /root/autodl-tmp/workdir
source embodied_env.sh
./launch_embodied.sh v1 reproduce --method checks
tail -n 10 "$BASE/logs/pipeline_v1.log"
cat "$BASE/logs/pipeline_v1.status"
```

| 实验 | 参数，接在 `./launch_embodied.sh v1` 后 |
|---|---|
| 恢复长任务队列并重建报告 | `reproduce --method resume` |
| MMToM-QA 逐视频清点 | `reproduce --direction 02 --method video` |
| LOLA-Ex 原始 IPD | `reproduce --direction 04 --method lola` |
| BM25、Contriever、Stella 串行 | `reproduce --direction 06` |
| 单一检索器 | `reproduce --direction 06 --method bm25`、`contriever` 或 `stella` |
| CIFAR-10-C 全部原版入口串行 | `reproduce --direction 09` |
| CIFAR-10-C 单项 | `reproduce --direction 09 --method cotta`，也可指定 `source`、`norm`、`tent_continual` 或 `tent_wrn` |
| 核查提交的实测与报告 | `audit` |

`checks` 只检查数据和环境，结果写入 [checks.json](checks.json)。未提供完整评测条件的项目见清单，不能将检查计为通过。LOLA-Ex 使用仓库默认记忆一步策略、折扣 0.96、50 次随机初始化和 200 次更新。作者脚本没有固定随机数。完整日志再次运行时仅解析一次，不抽取更有利的结果。

视频入口验证 HTTP 206、归档版本、路径和解压 CRC，单次落盘一个 episode，完成清点后移除该临时目录。当前服务器拒绝 Range 请求，程序会立即终止。清点不执行远程提供的 pickle，不构成视频模型推理。

检索器从官方模块调用 `batch_get_retrieved_context_and_eval`，保留分词、用户消息筛选、作者批量大小、模型精度、排序和评测函数。将进程池改为单进程，复用模型。每一题原子保存全部排名，重启时按代码、依赖、模型和输入指纹寻找已有题目，检验 ID 和排除标记。中断时至多重做当前一道题。训练与推理不同，评测脚本不执行训练。

## 资源准备

当前工作目录外的 `$BASE/v1` 放置第三方仓库、数据和环境。不要提交其中原始数据或权重。已有 Python 3.12 环境和 CUDA 版 PyTorch 2.5.1 的新主机可按如下命令准备检索部分。

```bash
source embodied_env.sh
mkdir -p "$BASE/v1/repos" "$BASE/v1/envs" "$BASE/v1/artifacts"
git clone https://github.com/xiaowu0162/LongMemEval.git "$BASE/v1/repos/LongMemEval"
git -C "$BASE/v1/repos/LongMemEval" checkout --detach 9e0b455f4ef0e2ab8f2e582289761153549043fc
python -m pip install --no-deps --target "$BASE/v1/envs/long" -r reproduction/long-requirements.txt
python -m embodied_shared.v1.download long contriever stella
```

依赖清单是既有虚拟环境的覆盖层，仍需基础环境的 httpx、requests、torchvision、regex 等。离线加载前，下载器对 Hugging Face 的普通文件检查 Git blob ID，对大文件检查 SHA-256。断开的分块可续传。官方原版数据文件名没有扩展名。不要将已改名的清洗版复制到这个路径。Stella 使用作者自定义模型代码及 1024 维投影。

LOLA 使用 `$BASE/v1/envs/py37/bin/python`，在 `$BASE/v1/repos/lola-code` 检出 [sources.json](sources.json) 记录的 LOLA 版本。可用该解释器将 [LOLA 依赖](lola-requirements.txt) 安装到 `$BASE/v1/envs/tfsupport`。本机把 gym、tensorflow 和其余依赖分别放在 oldgym、tf37、tfsupport 目录，避免改变 v0 的 Python 环境。LOLA 只用 CPU，也遵循同一把锁。

数据检查另需同一仓库锁定表中的 MMToM-QA、overcooked_ai、MemoryBank-SiliconFriend-code、DialFRED-code、prism-alignment-code、reflexion-code 和 CREMA-D-code 目录，以及 gymnasium 1.1.1 和作者发布的三个 Cramped Room 模型参数文件。PRISM 的 data 目录需包含 survey、conversations 和 utterances 三份 JSONL。仅保留总数、分布和文件摘要。未请求模型计费接口。

若需复查已有的 Qwen2.5-VL-7B，可在本机运行 `python -m embodied_shared.v1.qwen`。该命令将 `$BASE/models/qwen` 对照 `$BASE/models/metadata.json` 中锁定的仓库与版本逐文件核验。

## CIFAR-10-C

镜像的压缩包长度和哈希以 [TensorFlow Datasets 原包校验表](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/url_checksums/cifar10_corrupted.txt) 为准。下载器锁定 [Hugging Face 镜像](https://huggingface.co/datasets/torch-uncertainty/CIFAR-C/tree/3be057031bfbefe4a6d0844e4e21516085558c04)。用 [CoTTA 的 RobustBench 源码](https://github.com/qinenergy/cotta/blob/c212a204b32be4005092e4323105a24a29ad2952/cifar/robustbench/model_zoo/cifar10.py) 指定的 [Google Drive 模型](https://drive.google.com/file/d/1t98aEuzeTL8P7Kpd5DIrCoCL21BNZUhC/view) 作为 `Standard.pt`，并记录本机 SHA-256。

在 `$BASE/v1/repos` 建立 cotta-code、tent-code、robustbench-code 和 autoattack-code，分别检出锁定表的 cotta、tent、robustbench-v0.1 和 autoattack 版本。最后一个包是 RobustBench 导入依赖，本次只评估自然损坏。用独立 Python 3.9.7 和作者指定的 PyTorch 1.10.0、torchvision 0.11.1 的 CUDA 11.3 版本。

```bash
source embodied_env.sh
py39="$BASE/v1/envs/py39/bin/python"
"$py39" -m pip install --target "$BASE/v1/envs/cotta" -r reproduction/cotta-requirements.txt
"$py39" -m pip install --target "$BASE/v1/envs/cotta" --no-deps --index-url https://download.pytorch.org/whl/cu113 torch==1.10.0+cu113 torchvision==0.11.1+cu113
mkdir -p "$BASE/v1/models/robustbench/cifar10/corruptions"
curl -fLS 'https://drive.usercontent.google.com/download?id=1t98aEuzeTL8P7Kpd5DIrCoCL21BNZUhC&export=download&confirm=t' -o "$BASE/v1/models/robustbench/cifar10/corruptions/Standard.pt"
python -m embodied_shared.v1.download cifar
python -m embodied_shared.v1.cifar prepare
```

运行作者的 `cifar10c.py`。CoTTA 依照论文的五次运行，用计划的五个种子。单个种子内 15 类损坏之间不得重新加载源模型。每 25 个推理批次持久化学生、教师、锚定模型、优化器、Python、NumPy、PyTorch CPU 和单卡 CUDA 的随机状态，以及已生成的预测。重启后，官方评分函数按原始顺序读取这些预测，不重复更新模型。已经完整落盘的种子直接复用。每个种子完成后以逐类指标替换临时快照。Tent 官方示例使用独立的 RobustBench v0.1，加上同一版 PyTorch 1.10.0，与示例要求的 1.8.1 不同。该 WRN 示例只能算衍生检查，和 Tent 原论文 R-26 分列。

## 断点恢复

断开终端后，已用 `nohup + setsid` 启动的任务仍运行。若进程或主机重启，以下命令按顺序恢复 Stella、双版本计分和 CIFAR-10-C，并在结束后刷新报告与图表。并发启动会被全局锁拒绝。恢复命令不推送 Git 变更。

```bash
cd /root/autodl-tmp/workdir
./launch_embodied.sh v1 reproduce --method resume
```

Stella 已提交的题目保存在 `$BASE/v1/artifacts/long/<指纹>/`。视觉快照在 `$BASE/v1/artifacts/cifar/<方法>/<指纹>/<种子>.pt`。快照经过 CRC、配置指纹、已处理批次数和 PyTorch 版本检查，仅加载本机产生的文件。批次状态先写临时文件，刷盘后原子替换。断点测试在 CPU 上分别调用两版 RobustBench 的原始计分函数，验证重启后模型、优化器、随机序列和分数均与不中断一致。GPU 浮点运算与 cuDNN 算法选择仍可能带来数值差异。

## 生成与校验

```bash
source embodied_env.sh
export PYTHONPATH="$PWD:$BASE/v1/envs/tools"
PYTHONPATH="$PWD:$BASE/v1/envs/long" python -m embodied_shared.v1.version_check
python -m embodied_shared.v1.reports
python -m embodied_shared.v1.plots
python -m pytest -q embodied_shared/tests [01][0-9]_*/tests
./launch_embodied.sh v1 audit
```

版本检查需要本机的原始 M 数据和包含 2024 年发布历史的仓库，会直接调用两个已核对 SHA-256 的计分代码段。已有分数和版本检查输出的机器可直接运行审计。审计从逐题记录重新计算数值并逐文件比对渲染结果。图只表达实际可核查的观测，检索图中全量 500 题的点为事后诊断。其余两类实验图无实测时不生成。原始实现和历史记录留在各目录原文件与 [v0 汇总](../SUMMARY_REPORT_v0.md)。

## 第二阶段

`train --direction 06 --method whi --seed 42 --step 0` 和 `evaluate --direction 06 --method whi --seed 42 --batch 0` 为受验收条件控制的入口。命令先检查该方向每一项必要基线，通过后才加载方向适配代码。当前版本没有通过全部验收的方向，尚未接入自研训练器，调用会报告阻塞。严禁回退执行 v0 作为 v1 结果。

统计模块按种子与样本指纹配对，检查预算上限、实耗和分组隔离。开发集锁定保留最强公平基线、比较家族和配置指纹。置信区间采用自由度 4 的双侧 t 分布。零方差配对差值的 p 值留空。数据检查使用原论文测试集的既定条件，不能用它选择创新方法参数。
