# 验证集优化记录

所有轮次共享训练集、种子及对照方法。消融操作为“取消继续观察价值”，使用各自初始配置。

## original

original_v0 的验证集主指标为 0.00000 ± 0.00000，未通过。

OPTIMIZE v1。上轮对 Binary-Classifier 的区间为 [+0.00000, +0.00000]，无额外硬约束。增加逆推优化步数以改善延续价值拟合。

original_v1 的验证集主指标为 0.00000 ± 0.00000，未通过。

OPTIMIZE v2。上轮对 Binary-Classifier 的区间为 [+0.00000, +0.00000]，无额外硬约束。降低停止头步长以改善边界稳定性。

original_v2 的验证集主指标为 0.00000 ± 0.00000，未通过。

original_v2 在 dev 对 Binary-Classifier 存在持平或落后的种子，配对区间 [+0.00000, +0.00000]。

## corrected

corrected_v0 的验证集主指标为 0.00000 ± 0.00000，未通过。

OPTIMIZE v1。上轮对 Binary-Classifier 的区间为 [+0.00000, +0.00000]，无额外硬约束。增加逆推优化步数以改善延续价值拟合。

corrected_v1 的验证集主指标为 0.00000 ± 0.00000，未通过。

OPTIMIZE v2。上轮对 Binary-Classifier 的区间为 [+0.00000, +0.00000]，无额外硬约束。降低停止头步长以改善边界稳定性。

corrected_v2 的验证集主指标为 0.00000 ± 0.00000，未通过。

corrected_v2 在 dev 对 Binary-Classifier 存在持平或落后的种子，配对区间 [+0.00000, +0.00000]。
