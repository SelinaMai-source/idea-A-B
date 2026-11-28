# PSR v0 研究决策

**尚未完成 baseline 优越性验证。建议只继续一轮受限的公平pilot，不建议当前就扩大投入或宣称论文竞争力。**

已经证明的范围：解析toy与实现相符；full/terminal梯度均值1.003576、方差2.990979，all-step mask均值0显示偏差，解析marginal方差1.996548。pCN从原rollout条件样本开始，ratio平均误差的MC区间覆盖0；固定上游的核心loss/gradient parity通过。真实23/7维环境、MH数据、极短BC和工程runner的验证结果单列，不证明机器人收益。

负面机制信号：rho=.15、M4的toy梯度方差2.963818，相对M1仅下降0.91%；并未接近独立后验平均的理想收益。固定目标长链12000样本的scalar ESS仅约84–117，高acceptance仍有强相关。随机未训练MLP上的末层投影诊断也只能作为开发线索。

terminal_only、ReinFlow、FPO、DPPO目前都尚未被PSR在Can/Square上超过；没有完整机器人训练seed可用于判断。相同交互预算和相同训练时间预算的结论均未知，不能称二者一致或不一致。

当前主要执行阻断是没有可访问的CUDA GPU/已配置远程worker；本机Apple M3的MPS不是本工程已验证的CUDA训练路径。工程检查还确实发现并修复了旧Robomimic导入、macOS OpenGL、环境controller/observable/solver恢复及headless变量继承问题；所有失败保留。机制方面最值得怀疑的是短pCN链混合带来的收益太小，额外前向/重建可能使同时间效率更差，目前不能排除ratio不稳定或BC初始化问题。

下一步最有信息量：在一张授权GPU上先完成匹配的flow/diffusion BC与K1/2/4初始化评估，再按Can seed97的完整六方法公平pilot测量。优先判断PSR相对terminal_only的收益是否足以支付posterior开销，同时修复论文baseline失配。每方法最多3候选、等预算，开发seed独立，正式测试前冻结配置。若仅胜prefix-mask或full-joint，不能作为继续大规模PSR投入的理由。

只有pilot显示可辨认机制收益和可接受成本后，再启动2任务×6方法×3seed的1M主矩阵；三seed仍仅探索，且固定BC未覆盖预训练不确定性。所有完整主结果目前为BLOCKED_COMPUTE，未用toy或短smoke冒充。

精确续跑命令见README；当前没有FROZEN.json，不能跳过pilot审计直接宣称主比较完成。
