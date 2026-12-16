# 02_CS_BToM · 复现及优化记录

核对问题、表征、原始推断和仓库解析代码。保留逐视频提取模块与访问失败记录。没有把作者提供的表征当作独立感知结果。

## 原任务核验

| 方法 | 状态 | 证据或限制 |
|---|---|---|
| BIP-ALM GPT-J | BLOCKED | 视频分段请求 HTTP 403，官方解析脚本语法错误且依赖 GPT-4，缺论文 LoRA。 |
| BIP-ALM LLaMA 2 | BLOCKED | 视频分段请求 HTTP 403，官方解析脚本语法错误且依赖 GPT-4，缺论文 LoRA。 |
| InstructBLIP | BLOCKED | 视频 ZIP 尾部 Range 请求 HTTP 403，官方 HF 仅提供问题及训练资源。 |
| Video-LLaMA 2 | BLOCKED | 视频 ZIP 尾部 Range 请求 HTTP 403，官方 HF 仅提供问题及训练资源。 |
| LLaVA | BLOCKED | 视频 ZIP 尾部 Range 请求 HTTP 403，官方 HF 仅提供问题及训练资源。 |
| GPT-4V | BLOCKED | 视频不可读且需原版收费模型。 |

## 自研方法

未调参，未评估独立测试集。预定消融与压力条件分别见 [组件清单](ablations_v1.json) 和 [条件清单](stress_test_v1.json)。

## 后续工作

核对可访问的视频和 LoRA 权重，按 episode 验证标签映射。先恢复未修改的端到端推理，再训练独立拒绝模型。
