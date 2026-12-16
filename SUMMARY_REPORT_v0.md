# 具身交互单卡验证汇总

按执行顺序列示。原式与修正版独立判定。dev 表示诊断或最后一轮验证，test 表示锁定后的留出评估。表中基线按原式所在划分选择，修正版的同划分比较见下文。缺失表示按协议未运行。

| 方向 | 证据 | 原式 / 修正版 | 主指标 | 最强基线 | 原式 | 修正版 | 优化轮次 | 理论范围 |
|---|---|---|---|---|---|---|---|---|
| [09_DE_TTA](09_DE_TTA/REPORT.md) | B | STOP (ABORTED) / STOP (ABORTED) | macro_f1 | dev Source-Only 0.31741 ± 0.00805 | dev original_v2 0.27648 ± 0.01208 | dev corrected_v2 0.27771 ± 0.01202 | 2 / 2 | 锚定漂移界依赖正定性，混合熵发散命题不成立 |
| [01_RA_ACP](01_RA_ACP/REPORT.md) | B | STOP (ABORTED) / STOP (ABORTED) | window_deviation | dev ACI 0.01994 ± 0.00373 | dev original_v2 0.03487 ± 0.00751 | dev corrected_v2 0.03313 ± 0.00880 | 2 / 2 | 单专家有累计覆盖恒等式，任意动态比较器存在下界 |
| [04_BASC](04_BASC/REPORT.md) | C | STOP (ABORTED) / PASS (SOTA) | joint_welfare | dev FCP 0.58729 ± 0.01446 | dev original_v2 1.04698 ± 0.00129 | test corrected_v2 1.05728 ± 0.00082 | 2 / 2 | 近端响应可微，截断误差可控，一般均衡收敛未证 |
| [08_DR_CR](08_DR_CR/REPORT.md) | C | STOP (ABORTED) / STOP (ABORTED) | attribution_accuracy | dev Retroformer 1.00000 ± 0.00000 | dev original_v2 0.00000 ± 0.00000 | dev corrected_v2 1.00000 ± 0.00000 | 2 / 2 | 原归因有反例，修正版仅在识别条件下估计条件均值 |
| [05_A_DOS](05_A_DOS/REPORT.md) | C | STOP (ABORTED) / STOP (ABORTED) | timing_regret | dev Binary-Classifier 0.00000 ± 0.00000 | dev original_v2 0.00000 ± 0.00000 | dev corrected_v2 0.00000 ± 0.00000 | 2 / 2 | 有限时域有误差递推，停时收敛还需要决策间隔 |
| [10_LC_NBA](10_LC_NBA/REPORT.md) | C | STOP (ABORTED) / STOP (ABORTED) | nsw | dev MaxMin-RLHF 0.72708 ± 0.00000 | dev original_v2 0.72439 ± 0.00001 | dev corrected_v2 0.72387 ± 0.00001 | 2 / 2 | 固定稳定项破坏不变性，归一化修正只处理统一缩放 |
| [02_CS_BToM](02_CS_BToM/REPORT.md) | B | PASS (SOTA) / PASS (SOTA) | conflict_accuracy | test Naive-Fusion 0.36667 ± 0.00722 | test original_v0 0.52778 ± 0.02369 | test corrected_v0 0.53611 ± 0.01577 | 0 / 0 | 正期望对数似然比足以保证一致，JS 本身不保证 |
| [07_AW_EVOI](07_AW_EVOI/REPORT.md) | C | PASS (SOTA) / PASS (SOTA) | success | test KnowNo-Ask 0.61667 ± 0.00000 | test original_v0 0.74444 ± 0.02646 | test corrected_v0 0.67778 ± 0.01969 | 0 / 0 | 互补问题反驳一般次模性，有限树可精确枚举 |
| [03_NG_CVaR_SI](03_NG_CVaR_SI/REPORT.md) | C | STOP (ABORTED) / STOP (ABORTED) | cvar_05 | dev PPO-Lagrangian 0.34199 ± 0.02662 | — | — | 0 / 0 | 标准化残差影响有界，策略单调性未证 |
| [06_WHI_MEM](06_WHI_MEM/REPORT.md) | C | PASS (SOTA) / PASS (SOTA) | long_recall | test Generative-Agents 0.25035 ± 0.02465 | test original_v0 0.60197 ± 0.00964 | test corrected_v0 0.59606 ± 0.01393 | 0 / 0 | 重置单臂可指数化，异质双预算的渐近最优性未证 |

## 后续扩展优先级

扩展建议先看原式，仅在原式未通过且修正版通过留出评估时单列修正版。优先考虑通过留出评估、满足约束、各配对区间下界为正的方案，再考虑证据等级、直接适用的理论保证、相对改进的区间下界和均值。未通过的入选项只建议补证，不能据此主张领先。

1. **02_CS_BToM** · 已通过项目比较。original_v0 在 test 对 Naive-Fusion 的配对差为 0.16111 ± 0.01684，区间 [+0.11928, +0.20294]。正期望对数似然比足以保证一致，JS 本身不保证。

2. **06_WHI_MEM** · 已通过项目比较。original_v0 在 test 对 Generative-Agents 的配对差为 0.35162 ± 0.02664，区间 [+0.28544, +0.41780]。重置单臂可指数化，异质双预算的渐近最优性未证。

3. **04_BASC** · 已通过项目比较。corrected_v2 在 test 对 FCP 的配对差为 0.46121 ± 0.01360，区间 [+0.42742, +0.49501]。近端响应可微，截断误差可控，一般均衡收敛未证。

## 证据边界与补证顺序

CS-BToM 应增加真实视频和独立拒绝标注，检查冲突识别与协作接受率之间的取舍。WHI-MEM 应与同等核实次数的策略比较。BASC 仅修正版入选，应在不同伙伴动力学和受约束的种群策略下重测。AW-EVOI 的成本由模拟器准确提供，需用未知成本和真实退出数据补证。其他未通过方向不做领先判断，NG-CVaR-SI 甚至未通过失效诊断。

## 逐方向判定和配对区间

### 09_DE_TTA

失效诊断 TENT · macro_f1 · 0.03958 ± 0.01432 · [+0.00401, +0.07516]

original · original_v2 在 dev 对 Source-Only 存在持平或落后的种子，配对区间 [-0.07695, -0.00492]。

dev · original_v2 · Source-Only 0.31741 ± 0.00805，差值区间 [-0.07695, -0.00492] · TENT 0.26362 ± 0.00799，差值区间 [-0.01545, +0.04117] · CoTTA 0.30216 ± 0.00927，差值区间 [-0.06047, +0.00911] · EATA 0.26568 ± 0.00459，差值区间 [-0.01705, +0.03864] · SAR 0.26546 ± 0.00520，差值区间 [-0.01944, +0.04148]

corrected · corrected_v2 在 dev 对 Source-Only 存在持平或落后的种子，配对区间 [-0.07392, -0.00548]。

dev · corrected_v2 · Source-Only 0.31741 ± 0.00805，差值区间 [-0.07392, -0.00548] · TENT 0.26362 ± 0.00799，差值区间 [-0.01220, +0.04039] · CoTTA 0.30216 ± 0.00927，差值区间 [-0.06099, +0.01210] · EATA 0.26568 ± 0.00459，差值区间 [-0.01455, +0.03862] · SAR 0.26546 ± 0.00520，差值区间 [-0.01683, +0.04133]

### 01_RA_ACP

失效诊断 KnowNo · window_deviation · 0.15050 ± 0.00807 · [+0.13045, +0.17055]

original · original_v2 在 dev 对 ACI 存在持平或落后的种子，配对区间 [-0.03859, +0.00874]。

dev · original_v2 · KnowNo 0.18300 ± 0.01089，差值区间 [+0.11949, +0.17678] · IntroPlan 0.27517 ± 0.03743，差值区间 [+0.15709, +0.32351] · ACI 0.01994 ± 0.00373，差值区间 [-0.03859, +0.00874]

corrected · corrected_v2 在 dev 对 ACI 存在持平或落后的种子，配对区间 [-0.03625, +0.00988]。

dev · corrected_v2 · KnowNo 0.18300 ± 0.01089，差值区间 [+0.12902, +0.17073] · IntroPlan 0.27517 ± 0.03743，差值区间 [+0.16781, +0.31627] · ACI 0.01994 ± 0.00373，差值区间 [-0.03625, +0.00988]

### 04_BASC

失效诊断 Myopic-PPO · exploitation_drift · 0.93538 ± 0.00000 · [+0.93538, +0.93538]

original · original_v2 在 dev 未满足硬约束，不能据主指标判优。

dev · original_v2 · FCP 0.58729 ± 0.01446，差值区间 [+0.42685, +0.49254] · MEP 0.57102 ± 0.01364，差值区间 [+0.44510, +0.50683] · COLE 0.56673 ± 0.01381，差值区间 [+0.44902, +0.51149] · Myopic-PPO 0.34151 ± 0.00000，差值区间 [+0.70226, +0.70868]

corrected · corrected_v2 在留出集通过全部门槛，最小区间下界对应 FCP。

test · corrected_v2 · FCP 0.59607 ± 0.01436，差值区间 [+0.42742, +0.49501] · MEP 0.57991 ± 0.01355，差值区间 [+0.44555, +0.50920] · COLE 0.57565 ± 0.01372，差值区间 [+0.44944, +0.51384] · Myopic-PPO 0.35182 ± 0.00000，差值区间 [+0.70342, +0.70752]

### 08_DR_CR

失效诊断 Reflexion · recency_error · 1.00000 ± 0.00000 · [+1.00000, +1.00000]

original · original_v2 在 dev 对 Retroformer 存在持平或落后的种子，配对区间 [-1.00000, -1.00000]。

dev · original_v2 · Reflexion 0.00000 ± 0.00000，差值区间 [+0.00000, +0.00000] · Retroformer 1.00000 ± 0.00000，差值区间 [-1.00000, -1.00000] · Monte-Carlo 0.00000 ± 0.00000，差值区间 [+0.00000, +0.00000]

corrected · corrected_v2 在 dev 对 Retroformer 存在持平或落后的种子，配对区间 [+0.00000, +0.00000]。

dev · corrected_v2 · Reflexion 0.00000 ± 0.00000，差值区间 [+1.00000, +1.00000] · Retroformer 1.00000 ± 0.00000，差值区间 [+0.00000, +0.00000] · Monte-Carlo 0.00000 ± 0.00000，差值区间 [+1.00000, +1.00000]

### 05_A_DOS

失效诊断 Fixed-Threshold · premature · 0.62778 ± 0.01735 · [+0.58468, +0.67087]

original · original_v2 在 dev 对 Binary-Classifier 存在持平或落后的种子，配对区间 [+0.00000, +0.00000]。

dev · original_v2 · Fixed-Threshold 0.90239 ± 0.02526，差值区间 [+0.83964, +0.96513] · Binary-Classifier 0.00000 ± 0.00000，差值区间 [+0.00000, +0.00000] · ReAct-Proactive 0.55102 ± 0.04231，差值区间 [+0.44591, +0.65613]

corrected · corrected_v2 在 dev 对 Binary-Classifier 存在持平或落后的种子，配对区间 [+0.00000, +0.00000]。

dev · corrected_v2 · Fixed-Threshold 0.90239 ± 0.02526，差值区间 [+0.83964, +0.96513] · Binary-Classifier 0.00000 ± 0.00000，差值区间 [+0.00000, +0.00000] · ReAct-Proactive 0.55102 ± 0.04231，差值区间 [+0.44591, +0.65613]

### 10_LC_NBA

失效诊断 Linear-RLHF · member_bias · 0.69863 ± 0.00087 · [+0.69646, +0.70080]

original · original_v2 在 dev 对 MaxMin-RLHF 存在持平或落后的种子，配对区间 [-0.00272, -0.00266]。

dev · original_v2 · Online-DPO 0.41653 ± 0.00234，差值区间 [+0.30207, +0.31365] · MaxMin-RLHF 0.72708 ± 0.00000，差值区间 [-0.00272, -0.00266] · Linear-RLHF 0.44443 ± 0.00077，差值区间 [+0.27803, +0.28189]

corrected · corrected_v2 在 dev 对 MaxMin-RLHF 存在持平或落后的种子，配对区间 [-0.00325, -0.00318]。

dev · corrected_v2 · Online-DPO 0.41653 ± 0.00234，差值区间 [+0.30151, +0.31316] · MaxMin-RLHF 0.72708 ± 0.00000，差值区间 [-0.00325, -0.00318] · Linear-RLHF 0.44443 ± 0.00077，差值区间 [+0.27757, +0.28131]

### 02_CS_BToM

失效诊断 Naive-Fusion · conflict_accuracy · 0.16250 ± 0.01816 · [+0.11738, +0.20762]

original · original_v0 在留出集通过全部门槛，最小区间下界对应 Naive-Fusion。

test · original_v0 · Pure-VLM-CoT 0.29444 ± 0.01925，差值区间 [+0.13460, +0.33207] · BIP-ALM 0.21111 ± 0.02055，差值区间 [+0.20713, +0.42621] · Naive-Fusion 0.36667 ± 0.00722，差值区间 [+0.11928, +0.20294]

corrected · corrected_v0 在留出集通过全部门槛，最小区间下界对应 Naive-Fusion。

test · corrected_v0 · Pure-VLM-CoT 0.29444 ± 0.01925，差值区间 [+0.16352, +0.31981] · BIP-ALM 0.21111 ± 0.02055，差值区间 [+0.23477, +0.41523] · Naive-Fusion 0.36667 ± 0.00722，差值区间 [+0.14790, +0.19099]

### 07_AW_EVOI

失效诊断 Max-Entropy · dropout · 0.62222 ± 0.01577 · [+0.58304, +0.66141]

original · original_v0 在留出集通过全部门槛，最小区间下界对应 KnowNo-Ask。

test · original_v0 · Max-Entropy 0.37083 ± 0.02500，差值区间 [+0.34034, +0.40688] · DialFRED 0.38611 ± 0.02295，差值区间 [+0.32248, +0.39419] · KnowNo-Ask 0.61667 ± 0.00000，差值区间 [+0.06204, +0.19351]

corrected · corrected_v0 在留出集通过全部门槛，最小区间下界对应 KnowNo-Ask。

test · corrected_v0 · Max-Entropy 0.37083 ± 0.02500，差值区间 [+0.28540, +0.32849] · DialFRED 0.38611 ± 0.02295，差值区间 [+0.27097, +0.31237] · KnowNo-Ask 0.61667 ± 0.00000，差值区间 [+0.01220, +0.11003]

### 03_NG_CVaR_SI

失效诊断 Online-DPO · cvar_05 · -0.80318 ± 0.84891 · [-2.91198, +1.30563]

original · Online-DPO 仅有 0 个种子符合预期，无法确认失效，未运行方法和测试。

corrected · Online-DPO 仅有 0 个种子符合预期，无法确认失效，未运行方法和测试。

### 06_WHI_MEM

失效诊断 MemoryBank · long_recall · 0.25790 ± 0.00886 · [+0.23590, +0.27991]

original · original_v0 在留出集通过全部门槛，最小区间下界对应 Generative-Agents。

test · original_v0 · MemoryBank 0.09848 ± 0.00296，差值区间 [+0.48668, +0.52030] · Generative-Agents 0.25035 ± 0.02465，差值区间 [+0.28544, +0.41780] · RAG-Recency 0.07930 ± 0.01599，差值区间 [+0.47743, +0.56790]

corrected · corrected_v0 在留出集通过全部门槛，最小区间下界对应 Generative-Agents。

test · corrected_v0 · MemoryBank 0.09848 ± 0.00296，差值区间 [+0.46915, +0.52603] · Generative-Agents 0.25035 ± 0.02465，差值区间 [+0.26604, +0.42539] · RAG-Recency 0.07930 ± 0.01599，差值区间 [+0.45770, +0.57582]

## 范围

验证使用 MELD 文本及 ALFRED 轨迹注释。B 级使用受控输入变化，C 级使用真实模型输出驱动数学环境。没有官方仿真榜单成绩。三个种子无法刻画跨任务、跨人群和模型版本的变异。每组区间基于配对样本标准差和自由度为二的双侧 t 分位数。详见 [复现说明](EMBODIED.md)。
