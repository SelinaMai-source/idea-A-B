# Experiment protocol — development specification, MAIN NOT FROZEN

本文件和 common.yaml 为预先记录的 v0 设计；无六方法 Can pilot 结果时不得标记正式冻结。`psr freeze` 检查六个131072-step pilot COMPLETE、pilot_decision.json，然后保存 common config、main queue、本文及 development decision 的 SHA256。正式任务启动会检查 hash。主实验开始前补齐 pilot 实测吞吐/更新/评估/显存、全部最多3个候选的尝试记录和36-run耗时估算。当前 GPU 缺失，没有候选被测试或选胜。

任务 Can / Square MH lowdim；DPPO固定版本 script/download_url.py 的准确 MH 路径，不使用PH或images。env metadata复制自该 SHA。输入顺序 eef_pos, eef_quat, gripper_qpos, object，实际数据/环境验证23/7；action horizon H4、K2、cond1。上游预处理归一化文件为固定 all-demo min/max，已经归一化的 npz 不再次变换，也不声称统计只来自本次 train。若上游有train/val archives，先合并轨迹，再以 NumPy default_rng(20261128).permutation 固定90/10，split保存来源archive+trajectory index。上游npz未保留原HDF5 ID，应明确这个身份限制。只用完整长度H窗口，不跨episode。

每任务 flow BC 和 diffusion BC 各100000 Adam steps，batch256，lr1e-4，wd1e-6，EMA .995，seed42；相同窗口曝光预算25600000。每1000步用固定 seed20261128 的4×256 validation窗口和固定BC噪声计算EMA loss；最小validation loss checkpoint，ties保留较早，机器人成绩不参与选择。每家族3个RL seed共用一个BC权重，保存SHA256；不包含BC seed不确定性。100k完成后才允许主队列，短CPU smoke checkpoint在单独命名空间且拒绝主训练使用。

共同主干 actor/critic [256,256,256] Mish，无dropout，time embedding16；记录实际参数量。flow linear CFM；strict L4 sigma.05；PSR M4 rho.15。diffusion epsilon BC D20；DPPO ft10。论文方法专有设置见BASELINE_AUDIT与源码。strict全组相同超参数。初始各K1/2/4用实际部署sampler分别评估；deterministic BC anchor单列。未训练随机策略不算BC表现。

开发：Can seed97，每方法131072 primitive steps，6方法全部运行，最多3候选每法同等可用预算，开发evaluation seeds710000..710199。主实验：2任务×6方法×seeds0,1,2，每run1048576 steps，按task/seed块执行，循环位移+反转排序写入main_queue。4096 decision transitions/update，4 CPU env workers，单GPU、顺序任务；microbatch256，10 PPO epochs。每65536 primitive steps eval50，initial/final200；主evaluation seeds810000..810199。初始/末尾使用200的前50亦为常规共同seeds，不选择训练中峰值。chunk提前结束计实际步数，不计posterior为环境交互。

每run保存config/manifest/environment/metrics/eval_episodes/diagnostics/status/train.log。失效、失败、中断和恢复全部保留。resume从最后完整update checkpoint，包含策略/critic/optimizers、独立RNG、环境state和随机状态，核对配置/BC hash。发生失败的半个update不从内存续接。SIGINT/SIGTERM在安全update边界存盘；下次用同配置--resume。主入口不得使用随机初始化冒充共同BC。

硬件缺CUDA或没有授权remote入口时，36run全部BLOCKED_COMPUTE；缺失成功率null/空值，steps=0仅是计数。预算最多48h新增单卡worker墙钟，BC、pilot、training、evaluation分别记录，并在worker ledger累加。机器人CUDA路线锁Torch2.4.0（Linux默认CUDA12依赖见uv.lock），Robomimic0.4.0@7c66e7a / Robosuite1.4.1 / Gym.23.1 / MuJoCo2.3.7。GPU型号/驱动实际兼容性需在GPU主机preflight后才可声明验证。macOS不安装Linux egl-probe；无Kitchen/Furniture/D4RL可选任务。

指标：完整预算末尾success；AUC_env = trapz(success, primitive_steps)/B，必须有0与B的共同网格；未完成B不混入完整主表。80%首次达到只按观测eval grid，不插值且未达到写NOT_REACHED，未运行留空。compute匹配只用各方法都有数据的共同时间区间，线性插值不外推，报告实际steps；training time包含环境/推理/posterior/MH/loss/optimization，eval单列，端到端wall单列，BC另列。额外same-time Can对照只有pilot确定强baseline且预算允许才运行，terminal和强baseline可多交互，必须记录实际额外步数。当前未执行，不声称完成。

统计单位是独立训练seed。原始seed结果、mean/std(ddof1)、PSR相对各baseline的配对差值与t95区间（df=n-1），n3区间很宽且依赖假设，仅探索性证据。evaluation episodes不能充当独立training seeds；不换坏seed、不删失败run、不用主测试选rho/lr/M或BC。各结论独立判定支持/不确定/不支持/未完成，不作总体winner。toy机制通过不证明baseline优势。

机制诊断：acceptance、suffix RMS movement、logratio quantiles、clip fraction、posterior time；固定toy posterior targets的long chain scalar V autocorrelation/ESS单列诊断成本。M4不报告逐链ESS。随机未训练MLP只对固定末层随机投影做development检查，明确不是机器人结果；完整冻结BC上的同类诊断仍待BC。

扩展预算2097152/seeds0..4配置已提供，尚未运行；原论文训练预算应按原配置的env×decision×actsteps记录为配置对照，不能视为本项目实际完成。1M下无优势不证明更长预算无优势。
