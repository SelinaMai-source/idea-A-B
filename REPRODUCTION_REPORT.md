# 论文复现与资源审计 · 12.12_v1

正式状态仅采用原任务的作者程序。确定性指标按论文小数位验收，随机回报按作者给出的标准差区间验收。缺少可靠数值锚点的图不做目测验收。

完整来源、SHA、数据、权重校验值、候选命令和实际输出见 [机器清单](reproduction/manifest.json) 和 [仓库锁定表](reproduction/sources.json)。未执行项目的命令只用于定位原始入口。空白表示未取得实测值。

| 方向 | 方法 | 原文 | 指标 | 目标 | 本机 | 本机 − 论文 | 状态 | 限制或范围 |
|---|---|---|---|---|---|---|---|---|
| 02 | BIP-ALM GPT-J | [Table 1](https://aclanthology.org/2024.acl-long.851.pdf) | MMToM-QA Multimodal Acc (%) | 75.3 | — | — | BLOCKED | 视频分段请求 HTTP 403，官方解析脚本语法错误且依赖 GPT-4，缺论文 LoRA。 |
| 02 | BIP-ALM LLaMA 2 | [Table 1](https://aclanthology.org/2024.acl-long.851.pdf) | MMToM-QA Multimodal Acc (%) | 76.7 | — | — | BLOCKED | 视频分段请求 HTTP 403，官方解析脚本语法错误且依赖 GPT-4，缺论文 LoRA。 |
| 02 | InstructBLIP | [Table 1](https://aclanthology.org/2024.acl-long.851.pdf) | MMToM-QA Multimodal Acc (%) | 46.7 | — | — | BLOCKED | 视频 ZIP 尾部 Range 请求 HTTP 403，官方 HF 仅提供问题及训练资源。 |
| 02 | Video-LLaMA 2 | [Table 1](https://aclanthology.org/2024.acl-long.851.pdf) | MMToM-QA Multimodal Acc (%) | 40.2 | — | — | BLOCKED | 视频 ZIP 尾部 Range 请求 HTTP 403，官方 HF 仅提供问题及训练资源。 |
| 02 | LLaVA | [Table 1](https://aclanthology.org/2024.acl-long.851.pdf) | MMToM-QA Multimodal Acc (%) | 43.5 | — | — | BLOCKED | 视频 ZIP 尾部 Range 请求 HTTP 403，官方 HF 仅提供问题及训练资源。 |
| 02 | GPT-4V | [Table 1](https://aclanthology.org/2024.acl-long.851.pdf) | MMToM-QA Multimodal Acc (%) | 44.0 | — | — | BLOCKED | 视频不可读且需原版收费模型。 |
| 04 | COLE-SV 1:3 | [Table 1](https://arxiv.org/pdf/2302.04831) | Overcooked Cramped Room 1:3 专家组平均回报 | 212.8 | — | — | BLOCKED | 官方交叉评测的 SP/PBT/MEP/FCP 专家种子为 TBD。公开 Web 模型未给出表中完整伙伴映射。 |
| 04 | MEP | [Fig. 4a](https://arxiv.org/pdf/2112.11701) | Overcooked HProxy 回报 | — | — | — | BLOCKED | COLE 实现为第三方版本，缺原论文同版 HProxy、完整种群和数值验收区间。 |
| 04 | FCP | [Fig. 5–6](https://arxiv.org/pdf/2110.08176) | Overcooked 留出策略及真人合作 | — | — | — | BLOCKED | COLE 移植缺原始独立训练伙伴群与真人实验条件。 |
| 04 | [LOLA-Ex](reproduction/lola.json) | [Table 3](https://arxiv.org/pdf/1709.04326) | IPD 最终归一化折扣回报 | -1.06 ± 0.19 | -1.019678 | 0.040322 | REPRODUCED | 只验收 IPD 的 R 列，不外推到 TFT、IMP 或 Overcooked。 |
| 04 | PPO | [§5](https://arxiv.org/pdf/1707.06347) | 原始连续控制任务 | — | — | — | BLOCKED | Overcooked SP 与 Safety Gym 版本均为迁移，未锁定原论文环境和策略。 |
| 06 | [BM25](reproduction/long_bm25.json) | [Table 9](https://arxiv.org/pdf/2410.10813) | LongMemEval_M session K=V Recall@5 | 0.634 | 0.568019 | -0.065981 | MISMATCH | 当前作者脚本的 419 题口径未达论文精度。不同分母见下表。 |
| 06 | [Contriever](reproduction/long_contriever.json) | [Table 9](https://arxiv.org/pdf/2410.10813) | LongMemEval_M session K=V Recall@5 | 0.723 | 0.689737 | -0.033263 | MISMATCH | 当前作者脚本的 419 题口径未达论文精度。不同分母见下表。 |
| 06 | [Stella V5](reproduction/long_stella.json) | [Table 9](https://arxiv.org/pdf/2410.10813) | LongMemEval_M session K=V Recall@5 | 0.720 | 0.670644 | -0.049356 | MISMATCH | 当前作者脚本的 419 题口径未达论文精度。不同分母见下表。 |
| 06 | MemoryBank | [Table 2](https://arxiv.org/pdf/2305.10250) | 英文人工判定检索准确率 | 0.809 | — | — | BLOCKED | 中英文问题可读，缺原始人工评分协议所需评审与完整评测程序。 |
| 06 | Generative Agents | [Fig. 8](https://arxiv.org/pdf/2304.03442) | Smallville 可信度排序 | — | — | — | BLOCKED | 原始模型服务及真人排序评审不可用。 |
| 07 | RL anytime | [Table I](https://arxiv.org/pdf/2202.13330) | DialFRED valid unseen SR (%) | 33.6 | — | — | BLOCKED | Questioner 对象和 Performer 目录均返回 S3 AccessDenied，E.T. 链接超时。 |
| 07/01 | KnowNo | [Table 1](https://arxiv.org/pdf/2307.01928) | 真实桌面重排 Task Succ | 0.74 | — | — | BLOCKED | 未提供论文设备与 PaLM 2-L。作者 Colab 的模型不同。 |
| 07 | Max-Entropy | — | DialFRED 问题选择 | — | — | — | BLOCKED | 计划未给出独立论文锚点，移植需同一 Performer 权重，S3 返回 403。 |
| 10 | MaxMin-RLHF | [Table 2](https://arxiv.org/pdf/2402.08925) | P3 平均胜率 (%) | 56.67 | — | — | BLOCKED | 官方脚本指定 gpu80 并要求 GPT-4 评审，未调用。PRISM 迁移不替代 P3。 |
| 10 | Single-RM RLHF 1:1 | [Table 2](https://arxiv.org/pdf/2402.08925) | P3 平均胜率 (%) | 54.24 | — | — | BLOCKED | 官方脚本指定 gpu80 并要求 GPT-4 评审，未调用。PRISM 迁移不替代 P3。 |
| 10/03 | Online DPO | [Table 2](https://arxiv.org/pdf/2402.04792) | TL;DR 胜率 (%) | 63.74 | — | — | BLOCKED | 缺论文 PaLM 系列训练和反馈模型。 |
| 10 | MaxMin-RLHF GPT-2 | [Fig. 5](https://arxiv.org/pdf/2402.08925) | IMDb 情感与简洁度联合偏好 | — | — | — | BLOCKED | 官方仓库提供 Tulu 训练脚本，未发现论文小模型的原始数据生成和评测入口。 |
| 05 | Hybrid | [Fig. 5](https://arxiv.org/pdf/2010.09890) | Watch-And-Help 成功率与加速 | — | — | — | BLOCKED | 官方 Linux 模拟器、Watch 数据和模型压缩包均返回 HTTP 403。 |
| 05 | Hierarchical Planner | [Fig. 5](https://arxiv.org/pdf/2010.09890) | Watch-And-Help 成功率与加速 | — | — | — | BLOCKED | 官方 Linux 模拟器、Watch 数据和模型压缩包均返回 HTTP 403。 |
| 05/08 | ReAct | [Table 3](https://arxiv.org/pdf/2210.03629) | ALFWorld 六次最佳 SR (%) | 71 | — | — | BLOCKED | 原版 PaLM 不可用，公开 GPT-3 脚本也需收费调用。 |
| 08/03 | Reflexion | [Fig. 3a](https://arxiv.org/pdf/2303.11366) | ALFWorld 解出任务数 / 134 | 130 | — | — | BLOCKED | 作者日志仅作复算。缺原始闭源推理服务。 |
| 08 | Retroformer | [Table 2](https://arxiv.org/pdf/2308.02151) | ALFWorld GPT-4 r=1 N=1 SR (%) | 95.62 | — | — | BLOCKED | 开源回顾模型不能替代 GPT-4 Actor。 |
| 03 | PPO-Lagrangian | [Table 1](https://cdn.openai.com/safexp-short.pdf) | SG18 平均归一化回报 | 0.24 | — | — | BLOCKED | 缺同版 MuJoCo / mujoco_py 运行环境和完整任务对照。 |
| 09 | Tent | [Table 2](https://arxiv.org/pdf/2006.10726) | CIFAR-10-C severity 5 error (%) | 14.3 | — | — | BLOCKED | 缺 ResNet-26 同版训练权重。作者示例为 WRN-28-10，单列为 ADAPTED。 |
| 09 | [CoTTA](reproduction/cifar_cotta.json) | [Table 2](https://arxiv.org/pdf/2203.13591) | CIFAR-10-C 连续平均误差 (%) | 16.2 ± 0.1 | 16.282000 | 0.082000 | CHECKPOINT_VERIFIED | 仅检验最高强度的标准顺序。未进行情绪任务迁移。 |
| 09 | EATA | [Table 2](https://arxiv.org/pdf/2204.02610) | ImageNet-C Gaussian error (%) | 65.0 | — | — | BLOCKED | 缺 ImageNet 验证集及完整 ImageNet-C。 |
| 09 | SAR | [Table 2](https://arxiv.org/pdf/2302.12400) | ImageNet-C 在线混合平均准确率 (%) | 37.2 | — | — | BLOCKED | 缺完整 ImageNet-C 及论文权重。 |
| 01 | ACI | [Fig. 2](https://arxiv.org/pdf/2106.00170) | 原始分县顺序预测 | — | — | — | BLOCKED | 仓库只含函数和说明，未附原始有序输入和划分。 |
| 01 | IntroPlan Conformal | [Table 1](https://arxiv.org/pdf/2402.06529) | Safe Mobile Manipulation SR (%) | 87.5 | — | — | BLOCKED | 缺原始 GPT-4 及当时的 logit_bias 行为，作者 Llama 版单列。 |

## LongMemEval 的分母核查

[原始 M 数据](https://huggingface.co/datasets/xiaowu0162/longmemeval) SHA-256 为 `fb5413e3b077c62927daab794836991a2fcfa61ceacab57dc679fb02daaff2d9`。锁定会话粒度与 K=V，只索引用户消息，按作者的 recall_all 统计是否找全证据。作者工作进程按题调用，复用已加载模型。原始文本与完整排名保留在本机，提交逐题指标。

当前 [作者实现](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/retrieval/run_retrieval.py) 跳过 30 个拒答问题及 51 个无用户侧目标的问题。与 [发布版本](https://github.com/xiaowu0162/LongMemEval/blob/6a92d1ab7a7f8815525e43048f752f59e1d711a9/src/retrieval/run_retrieval.py) 的检索目录差异仅涉及汇总筛选和日志。旧版仅去掉拒答。下表使用同一组 500 份预测重新汇总，没有改排名、模型、预处理或检索参数。

| 检索器 | 汇总规则 | 题数 | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 |
|---|---|---|---|---|---|---|
| BM25 | 官方当前 | 419 | 0.568019 | 0.599482 | 0.656325 | 0.626261 |
| BM25 | 2024 发布脚本 | 470 | 0.614894 | 0.534432 | 0.693617 | 0.558305 |
| BM25 | 全量诊断 ADAPTED | 500 | 0.634000 | 0.516366 | 0.710000 | 0.539519 |
| Contriever | 官方当前 | 419 | 0.689737 | 0.711307 | 0.801909 | 0.743102 |
| Contriever | 2024 发布脚本 | 470 | 0.723404 | 0.634123 | 0.823404 | 0.662467 |
| Contriever | 全量诊断 ADAPTED | 500 | 0.736000 | 0.608337 | 0.834000 | 0.636250 |
| Stella V5 | 官方当前 | 419 | 0.670644 | 0.692641 | 0.756563 | 0.715999 |
| Stella V5 | 2024 发布脚本 | 470 | 0.706383 | 0.617482 | 0.782979 | 0.638306 |
| Stella V5 | 全量诊断 ADAPTED | 500 | 0.720000 | 0.594433 | 0.794000 | 0.614720 |

对 [两版程序逐项复算](reproduction/long_version_audit.json) 时，核对了原始数据、题号、检索目录差异及脚本哈希，并分别运行两版未改动的汇总代码。Contriever 在 2024 版本为 340/470，按三位小数为 0.723，与 Table 9 的 Recall@5 一致。该项历史版本结果独立保留。当前版本为 289/419，仍记为 MISMATCH。按逐题二元命中求均值，419 题无法产生舍入为 0.634 的值，500 题也无法产生 0.723。仅凭表中数字无法推断作者实际采用的全部筛选条件。

空目标集合会使作者代码中的 `all([])` 为真。BM25 全量结果的四个数按三位小数与 Table 9 一致，但它改变了官方筛选条件，不能用来覆盖当前脚本的差异。无作者确认前不以全量口径验收。正式复现用 NumPy 1.26.3、rank-bm25 0.2.2、Transformers 4.43.3。本机 Python 3.12 与 PyTorch 2.5.1+cu124 不同于作者推荐的 3.9 和 2.3.1。没有重新选种子或用测试集选择软件版本。

[检索分母图](06_WHI_MEM/results/plot_retrieval_audit_v1.png) · [LOLA 训练分布](04_BASC/results/plot_lola_reproduction_v1.png) · [作者日志曲线](08_DR_CR/results/plot_log_audit_v1.png)

## 阶段检查与作者日志复算

- [MMToM-QA](02_CS_BToM/results/plot_alignment_audit_v1.png) 的 600 题涉及 134 个视频。问题与多模态表示在时段、视频、题型和答案上对齐 600 题。抽取作者名称替换表后，题干完全一致 478 题。inference_raw 按行仅 300 个答案一致，不能直接拼接。Python 解析 text_parsing.py 时在第 210 行起的提示语报错。HTTP 后缀 Range 返回 403，HTTPS 的证书主机名不符。未下载完整视频。另见 [视频开放问题](https://github.com/chuanyangjin/MMToM-QA/issues/6)。
- [Qwen/Qwen2.5-VL-7B-Instruct](reproduction/qwen_files.json) 的 5 个分片已对照版本 `cc594898137f460bfe9f0759e9844b3ce807cfb5` 的 LFS 哈希核验，共 16,584,414,560 字节。没有调用 Qwen 替换原论文模型。
- Overcooked-AI 在 5 个布局的初始状态检查 180 组动作。只验证转移接口。COLE 训练分支 cross_evaluation.py 留有多组 TBD，网页模型和 BC 文件夹可读。
- MemoryBank 英文和中文各核到 100、100 个问题。人工打分未执行。
- [DialFRED](07_AW_EVOI/results/plot_split_audit_v1.png) 人工问答按 train、valid_seen、valid_unseen 划分为 49029、1998、1977 行。跨集合重复 (task, trial) 数为 0。S3 对象和目录分别实测 403。另见 [权重问题](https://github.com/xfgao/DialFRED/issues/19)。[E.T. 社区备份](https://github.com/alexpashevich/E.T./issues/13) 的 ZIP 目录可读取，仅有通用模型，缺专用权重。
- [PRISM](10_LC_NBA/results/plot_feedback_audit_v1.png) 有 1,500 份问卷，1,396 人参与 8,011 段对话。逐条检查 68,371 个评分与对话及用户的关联，未关联对话和评分分别有 0、0 条。没有推断家庭关系。
- [Reflexion 日志](reproduction/reflexion_log_audit.json) 第 12 轮累计解出 130/134，第 15 轮为 134/134。后续轮次未用于替换论文轮次。日志复算不算独立复现。
- CREMA-D 的 91 位说话人、7442 个片段共 22326 行投票。逐行检查六类票数与总票数，行平均熵 1.042778 bit。没有将多种呈现条件拼成单一标签，也未开展迁移实验。

## 开销与执行记录

**CIFAR-10-C 权重复评**

使用 [公开镜像](https://huggingface.co/datasets/torch-uncertainty/CIFAR-C/blob/main/CIFAR-10-C.tar)，核对 [TensorFlow Datasets 原包摘要](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/url_checksums/cifar10_corrupted.txt)。作者 [Tent 示例](https://github.com/DequanWang/tent) 每次改变损坏类型或强度都重置。其参照值来自 README。其余为 [CoTTA 表 2](https://arxiv.org/pdf/2203.13591) 的连续顺序。这里报告强度 5 的 15 类宏平均。CoTTA 论文报告五次随机运行的波动，未找到五个编号。此处依计划用 42、123、2026、777、999 分别从源模型开始连续适应。其余脚本保留默认种子 1。对照方法不计入新增的必要基线数。

| 运行 | 总样本量 | 参考误差 % | 实测误差 % | 耗时 s | 状态 |
|---|---|---|---|---|---|
| [Tent WRN 示例](reproduction/cifar_tent_wrn.json) | 750000 | 18.6 | 18.580667 | 528.0 | ADAPTED |
| [Source](reproduction/cifar_source.json) | 150000 | 43.5 | 43.519333 | 70.4 | CHECKPOINT_VERIFIED |
| [BN](reproduction/cifar_norm.json) | 150000 | 20.4 | 20.436667 | 67.3 | CHECKPOINT_VERIFIED |
| [Tent continual](reproduction/cifar_tent_continual.json) | 150000 | 20.7 | 20.522667 | 113.8 | MISMATCH |
| [CoTTA](reproduction/cifar_cotta.json) | 750000 | 16.2 | 16.282000 | 9032.5 | CHECKPOINT_VERIFIED |

[逐类误差图](09_DE_TTA/results/plot_cifar_reproduction_v1.png) 中 CoTTA 的误差棒表示五个种子的样本标准差。

- LOLA-Ex 进程前后空闲显存 24131 / 24131 MiB。使用作者随机初始化的 50 次训练，每次 200 次更新。两人的末步回报先取平均，跨次样本标准差 0.080230。
- BM25 进程前后空闲显存 24131 / 24131 MiB。检索及评分合计 22.74 秒，PyTorch 峰值分配 0.0 MiB。时间不含数据读取及模型加载。
- Contriever 进程前后空闲显存 24131 / 24131 MiB。检索及评分合计 1084.43 秒，PyTorch 峰值分配 2884.6 MiB。时间不含数据读取及模型加载。
- Stella V5 进程前后空闲显存 24131 / 24131 MiB。检索及评分合计 10616.54 秒，PyTorch 峰值分配 15877.8 MiB。时间不含数据读取及模型加载。
- CoTTA 进程前后空闲显存 24131 / 24131 MiB。五次完整评测的平均误差 16.282000%，样本标准差 0.019206 个百分点。
