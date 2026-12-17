# 04_BASC

## v3 · Overcooked-AI 2.0.0

本分支的实验使用官方五张地图、五个训练种子、六个基线和三个消融版本。详见 [v3 报告](REPORT_v3.md)、[实验协议](v3/PROTOCOL.md)、[复现与核验](v3/README.md) 和 [逐轮记录](results/optimization_log_v3.md)。[v2 报告](https://github.com/SelinaMai-source/idea-A-B/blob/dc415326f3e334a47e25e72be777add1cebf486b/04_BASC/REPORT.md) 保留在原分支历史中。

## 早期网格原型

在相同的协作网格起点、请求和随机数下切换固定与可塑伙伴，验证短视妥协是否提高利用漂移。

## 数据与配对

双代理在五乘五网格两端向交接点移动。任务类别决定交接坐标，曼哈顿距离差和模型置信度决定让行收益。将路径压缩成让行决策，固定伙伴和近端更新伙伴共享任务。

## 方法

以训练任务学习一个让行概率，部署时策略冻结，伙伴继续演化。人类近端目标为二次函数，三步自动微分计算逆 Hessian 向量积，约束针对相对初始值的利用漂移。

原式使用近端最优响应的隐式导数。修正版将惯性系数计入单步响应导数。

## 基线适配

FCP 使用多轮伙伴快照。[MEP](https://arxiv.org/abs/2112.11701) 增加总体熵并优先抽取低福利伙伴。COLE 使用偏好图入度重加权并扩充种群。Myopic-PPO 对单步伯努利动作使用截断代理目标。所有方法使用相同任务流和外层更新轮数。

## 指标与局限

长期联合福利按整段平均，漂移按正增量平均，安全检查按全段最大超额。收敛步数是此后始终在最终策略附近的首步，未稳定时记满步数。该网格模型不含 Overcooked-AI 的物体动力学。

## 运行

按 [统一环境说明](../EMBODIED.md) 准备数据和模型。单方向恢复命令如下。

```bash
cd /root/autodl-tmp/workdir
source embodied_env.sh
./launch_embodied.sh --only 04_BASC
```

[理论审计](THEORY.md) · [实验报告](REPORT.md) · [运行清单](results/run_manifest.json)
