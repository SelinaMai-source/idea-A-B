# 02_CS_BToM · 12.12_v1

**BLOCKED**　缺少通过验收的必要基线。自研训练、锁定测试、消融和压力实验均未启动。

[总清单](../REPRODUCTION_REPORT.md) · [本方向记录](results/metrics_v1.json) · [v0 报告](REPORT.md) · [优化记录](results/optimization_log_v1.md) · [设计](config_v1.json)

| 原任务基线 | 状态 | 本机指标 | 范围或缺口 |
|---|---|---|---|
| BIP-ALM GPT-J | BLOCKED | — | 视频分段请求 HTTP 403，官方解析脚本语法错误且依赖 GPT-4，缺论文 LoRA。 |
| BIP-ALM LLaMA 2 | BLOCKED | — | 视频分段请求 HTTP 403，官方解析脚本语法错误且依赖 GPT-4，缺论文 LoRA。 |
| InstructBLIP | BLOCKED | — | 视频 ZIP 尾部 Range 请求 HTTP 403，官方 HF 仅提供问题及训练资源。 |
| Video-LLaMA 2 | BLOCKED | — | 视频 ZIP 尾部 Range 请求 HTTP 403，官方 HF 仅提供问题及训练资源。 |
| LLaVA | BLOCKED | — | 视频 ZIP 尾部 Range 请求 HTTP 403，官方 HF 仅提供问题及训练资源。 |
| GPT-4V | BLOCKED | — | 视频不可读且需原版收费模型。 |

## A1 · 02_CS_BToM

旧实验只在文字上制造冲突，动作始终更可靠。视频端到端过程缺失。

**待验证的设计**

保留去先验通道似然，分开评估误导语言、视觉受损、双通道一致和独立拒绝。用真实帧估计可靠性，锁定视觉截点，扫描拒绝代价 0.1、0.5、1、2、5。

**理论范围**

对每个错误假设要求累计对数似然比线性正漂移且中心化和满足强大数律。有限假设与正先验下，错误后验比指数衰减。JS 距离只刻画分歧。

**下一步**

核对可访问的视频和 LoRA 权重，按 episode 验证标签映射。先恢复未修改的端到端推理，再训练独立拒绝模型。
