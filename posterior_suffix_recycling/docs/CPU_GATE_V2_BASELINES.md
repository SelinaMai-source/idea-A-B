# CPU gate v2 基线审计

结果范畴为 **official-code-adapted small-task comparison**。三种训练方式保留论文的算法核心，并使用共同 CPU 小任务、模型宽度和 RL 搜索预算。T1 的 flow BC 相同，DPPO 的 diffusion BC 使用相同示教、预算和模型宽度。T2 的 FPO 为从头训练，与当前官方环境适配设置对照。

| 方法 | 正式会议 | 固定上游 commit | 适配细节 |
| --- | --- | --- | --- |
| [DPPO](https://proceedings.iclr.cc/paper_files/paper/2025/hash/c0749c39aaff9e9e4c91f7118bf21b1e-Abstract-Conference.html) | ICLR 2025 | [cc7234a](https://github.com/irom-princeton/dppo/tree/cc7234ad7ff39a8f32de3af903606723a16f0648) | 20 步 DDPM，10 步微调，保留 denoising-MDP、每坐标 logprob clamp、executed prefix 归约、denoising discount 和动态 clip。CPU adapter 采用 constant actor LR。 |
| [ReinFlow](https://proceedings.neurips.cc/paper_files/paper/2025/hash/98d6f928497d9eaad9f320fb2db3040d-Abstract-Conference.html) | NeurIPS 2025 | [e722e15](https://github.com/ReinFlow/ReinFlow/tree/e722e151bed767f3ffef47527cf697f2358af55d) | 四步 learned-noise flow，保留路径 logprob/entropy 归一化、logprob clamp、0.01 clipping、0.03 entropy regularization。CPU adapter 采用 constant actor LR。 |
| [FPO](https://proceedings.iclr.cc/paper_files/paper/2026/hash/3d43cc5692bf68944ee7cd31b97d0c11-Abstract-Conference.html) | ICLR 2026 | [418c255](https://github.com/akanazawa/fpo/tree/418c2554f7cd22d52e14c07d951280929d73bf2f) | 标准高斯起点与十步 ODE 生成，保留 CFM 代理、50 对条件采样、`[-3,3]` proxy clamp、0.2 PPO clip 和 actor/critic 同步 linear schedule。 |

2026 年第七版 CCF 推荐目录的人工智能 A 类会议中，NeurIPS 和 ICLR 分别列为第 2 和第 7 项。CCF 公告页面对自动读取返回 HTTP 405，通过华东师大图书馆存档的 CCF 目录 PDF 核对原表。会议级别用于文献归档。 [CCF 正式发布](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [目录原件存档](https://lib.ecnu.edu.cn/_upload/article/files/e2/d9/dd45764345088869915f6b3617a4/28891f1f-eb8a-4000-a279-6e7141d92488.pdf)

从 pinned Python 源直接提取官方函数或语句，在共同输入上重测 actor loss、梯度、CFM proxy、ReinFlow 路径似然和 DDPM posterior mean。细节及最大差值见 [parity.json](../results/cpu_gate_v2/parity.json)。公开机器人实验使用的 UNet 等架构、批量和环境任务与当前 CPU 适配不同。机器人比较状态为 `NOT_TESTED`。
