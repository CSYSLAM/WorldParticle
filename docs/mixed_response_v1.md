# 五类混合模型：已实现的物理与运行契约

2026-10-30。研究目标仍以 [v4.1](plans/WorldParticle_VBD_Replacement_Plan_v4.1.md) 为准；本版本落实 [重新设计](architecture_v2.md) 的第一个混合场景闭环。

## 启动与当前范围

```bash
cd /home/oem/code/worldparticle
./run-mixed-live.sh
./run-mixed-live.sh --friction 0
./run-mixed-live.sh --friction 0.65
```

窗口运行**新结构 `mixed_response_v1`** 的共享权重，不运行旧 `SharedSolver`，不回放轨迹。五类对象为：固定＋转动关节机构、自由刚体、小型 tet 软体、带固定边的布、四段 cable。可以 Pause/Step/Reset；修改各对象材料或 Friction mu 后点击 Apply parameters + reset。鼠标施力进入同一 predictor。

当前物体各自与静态地面接触；joint/rod 内部已经双向传递力和力矩。物体之间的接触、附件和自接触仍待实现。参考关节只覆盖本场景的 FREE/FIXED/REVOLUTE/ROD，未声称所有官方 demo 已通过。仅支持固定 SI 单位、h=1/120 s、零材料阻尼；当前训练几何和参数覆盖在数据快照中。

窗口是在线计算。原生窗口实测约 25 FPS，完整推理子步约 35.6 ms，2 秒模拟用了约 9.73 秒墙钟；**尚未达到 1× 物理实时或研究中的两倍加速目标**。训练时争用 GPU 的旧窗口记录约 112 ms，单列保存，不用作最终性能结论。

输入资产为 [mixed_response.json](../assets/live/mixed_response.json)，checkpoint 位于本地 `checkpoints/mixed_response_v1/shared.pt`。权重和训练数据不进 Git，环境与本机路径参见已有环境快照及配置；推理配置从 checkpoint 自带快照读取。

## 物理目标与参考版本

物理契约 ID 为 `finite_elastic_plane_ipc_v1`，与 Newton 默认 ALM 接触模式区分。Newton source 固定为 `25298aea1691e060c86f95e8d2b773c898c006d3`，完整 VBD 仅由离线数据生成器调用。

教师显式设置：

```python
SolverVBD(
    rigid_compliant_alm=False,
    rigid_contact_hard=False,
    rigid_avbd_beta=0.0,
    rigid_avbd_alpha=0.0,
    rigid_joint_linear_ke=2e4,
    rigid_joint_angular_ke=2e3,
    particle_enable_self_contact=False,
    rigid_soft_enable_dat=False,
)
# 非 FREE 结构槽均设为有限软罚模式；无数值热启动。
```

这条路径是锁定版本仍支持的有限弹性/正则化摩擦路径，属于明确的首个目标选择。默认 ALM 的切向乘子、粘着、历史与驱动需后续建立原始—对偶契约；本版本不把它们静默改名为无历史摩擦。前一份默认 ALM 混合参考保存在 `reports/mixed_v2/`，未覆盖。

状态采用世界质心位置、XYZW quaternion、世界线速度和角速度；节点只启用平移三维，body/rod 启用完整六维。世界 ghost 与固定 DOF 显式 mask。初始目标采用与参考一致的带陀螺项半隐式积分、归一化 Euler quaternion predictor；内部修正使用 SO(3) Exp。速度由接受位姿差分恢复。

### 材料与结构

- tet/膜采用已审计的稳定 Neo-Hookean 离散能量，内部体积系数使用 λ+μ。布面与弯曲分开，弯曲能量为 `0.5 * edge_ke * rest_length * (theta-theta_rest)^2`。
- softbody 支持 μ/λ，或显式 E/ν 的 3D 转换；不把布料离散膜参数当作未定义厚度的 3D E。
- joint 锚点平移与相对旋转都进入物理残差；REVOLUTE 只惩罚角误差中被约束的两维。有限刚度加载偏移保留，不用几何投影把它硬化。
- rod 使用 DER 有限曲率 binormal 与 Bishop 运输后的扭转；平移/转动 Jacobian 产生同一对端点反力和偏心力矩。刚度从 **`model.joint_target_ke` 的实际离散系数**导出，不直接把 authoring 的 stretch/bend 数值当作每个关节的系数，从而保留 Newton 对参考长度的换算。
- 无 Dahl、塑性、损伤等历史。当前 rod 支持域要求相邻材料切向量点积大于 −0.9；近折叠/多圈驱动不在本版本保证中。

### 接触与摩擦

`ke/kd` 混合为算术平均，μ 混合为**几何平均** `sqrt(mu_a*mu_b)`。此前算术平均 μ 的说明和不同系数输入已纠正；旧训练两侧系数相等，原标签不变。独立不等系数验证见 `contact_mixing.json`。

| 几何量 | 当前值/含义 |
| --- | --- |
| 粒子数值半径 | 0.01 m；本契约粒子物理表面是节点/三角面位置 |
| 地面 shape margin | 0.01 m |
| 粒子接触激活距离 | 数值半径＋地面 margin = 0.02 m |
| box 接触激活偏置 | body margin＋地面 margin，默认 0.01 m |
| capsule 物理半径 | 默认 0.015 m，实际表面检查扣除它，再独立使用 margin |
| 候选 gap | 离线参考单列 0.04 m；部署直接穷举当前有限原语的平面支持点，不把 gap 当厚度 |

BOX 保留最深四个接触角点，CAPSULE 保留两端支持球。物理法向力为有限罚力加接近阻尼；切向力为参考的正则化 Coulomb 定律，epsilon 为 0.01 m/s。接触面的局部锚点在**物理时间步起点**建立，整步内随刚体运输；K 轮不会重置该锚点。旋转 capsule 的力、力矩和完整 6D 块已对照 Newton 局部函数，分单位记录误差。

## 新结构与数值接受

总残差 R 汇总惯性、材料、joint/rod 和非保守接触项。节点采用 3×3、body/rod 采用耦合 6×6 的局部度量，保留平移—转动交叉块。网络只对完整 R 产生共享响应，不另加任意位移 bias。

白化坐标下的响应为：

```
P = B + T^T (A_local + S^T U U^T S) T
delta = -W P W R
```

实际版本还学习正的实体局部倍率。A/U 通过显式材料、几何、候选状态和接受反馈条件化；四种实体 encoder 与共享 Transformer/响应头共同训练。同一 checkpoint 用于全部类型。当前采用规范几何排序后的静态稀疏 coarse pool；WorldParticle 动态 merge、完整 cross decoder、FiLM/LoRA 对照、全网单位/旋转与网格收敛尚未完成，不声称原网络完整复现或结构最终定型。

首轮质量归一化不能控制硬关节方向上的神经修正，已保留反例。现在对 T 使用**逆局部物理度量范数与交互分量内的 incidence 重叠数**缩放，保留 J 转置分配并使额外响应相对于 B 有界。新增检查覆盖八个数量级的刚度跨度。初始响应有小 PSD 扰动，`initial.pt` 和 `physical_only` 分开对照，不声称两者完全相同。

固定点性质为：有限完整 R=0 时，无论神经权重如何，更新严格为零。局部正定只提供算子性质；接受层独立处理非线性更新，不由此推断整步稳定。

每步预算：解析 predictor 一次、共享网络 K=4 次、局部残差/块四次，每轮最多五档 α={1,1/2,1/4,1/8,1/16}。各候选检查同一步的惯性＋弹性＋法向接触＋**冻结本轮法向载荷的摩擦增量模型**；法向载荷下轮重算。这是有明确时刻约定的局部接受模型，不是全系统保守机械能。判据在 FP64 求值，状态和网络为 FP32。

全残差经局部物理度量后的修正小于平移 `5e-7*L`、转角 `2e-6` 时，可标记内部数值收敛。大残差下零几何步幅不算成功；不能以冻结或部分推进代替请求的物理时长。

predictor 首先通过已证明的平面不变水平平移模式，再经过几何检查接受其余路径。对无固定 DOF、无外部连接、零摩擦的独立对象，恢复水平质心的解析惯性模式，避免有限 K 制造虚假滑动阻力。这个平面不变的共同平移保持节点间距离、tet 体积与所有平面间距；**增加跨对象接触/附件后必须重新设计该模式和路径合约**。

## 几何与状态提交

节点用线性路径，body 用平移＋Exp 旋转。每个平面支持点采用法向位移与 `|delta_theta|*|local_arm|` 的保守运动界，按独立交互分量限步。tet 使用三次行列式在整个线性提议前缀上的最小值，要求 detF≥0.05。共同水平平移另外有平面/tet 不变性依据。

当前只有一个 tet 对象和有限 BOX/CAPSULE 平面原语；入口要求五类各一个。未知几何、非法参数、初始穿地、非有限值、折叠域外或预算内无法接受时返回失败，不调用完整 VBD。物体互相相交、自接触、一般网格 CCD 不属于本版本几何覆盖；没有将此平面实现称为通用 DAT。

物理状态、速度和时间只在子步接受后提交。无历史材料/选定摩擦模型仅需 x/q/v/omega 与静态场景。真实历史材料、默认 ALM 和绕圈关节将另加持久状态，不任意补零。快照恢复、重排、批次隔离、固定位置/姿态、未来教师数据毒化和禁止 Newton 导入的独立 rollout 都有报告。

## 训练、留出和测量

数据为 10 个同拓扑参数场景×240 步，8 train / 1 validation / 1 development test；每项由 64/128 教师迭代对照并检查几何。另有两份未进入梯度或 checkpoint 选择的新材料组合，成对只改变有效摩擦 0/0.65。其输入在推理测量前保存到 `configs/mixed_response_frozen_test.json`；它们是本轮工程留出，尚非最终官方 demo 冻结测试。

共享模型 103982 参数，基础训练 1600 次、batch=8、horizon=4。验证 48 步 rollout loss 约 6.72→0.0266；随后 400 次精调尝试未改善验证分数，保留记录，最终仍选择基础训练第 1600 次权重。部署能独立推进完整 240 步，不用教师纠正。

| 新材料组合，2 秒独立 rollout | μ=0，位置 RMSE/L | μ=0.65，位置 RMSE/L |
| --- | ---: | ---: |
| joint | <0.001% | 0.001% |
| free rigid | 0.002% | 0.127% |
| softbody | 0.005% | 0.024% |
| cloth | 5.65% | 0.68% |
| cable | 0.052% | 0.034% |

L=0.4 m。零摩擦布料仍有可见长时漂移，未以整体平均掩盖。相同 K 的纯局部物理布料误差约 17.54%/6.64%，cable 约 0.273%；共享响应在这些问题上有实际收益，刚体已由局部块很好求解，学习版也有略差的项，全部逐项保留。此比较不是生产 VBD 的公平加速基线。

零摩擦 free box 的水平位移约 0.900 m；μ=0.65 时约 0.124 m，参考约 0.124 m。轨迹毒化对照误差为零。详细结果见 `reports/mixed_response_v1/frozen_evaluation.json`；材料扫描见 `parameter_response.json`；接触局部函数、结构算子、快照和窗口检查另存独立报告。

![新材料组合的摩擦位移对照](../reports/mixed_response_v1/friction_response.png)

validation 场景的输出消融：完整模型布料位置 RMSE/L=0.961%，只留学习局部倍率为 1.004%，去粗层为 0.963%，禁用局部倍率只留关系响应为 9.987%。粗层目前增益很小，不能宣称层次结构的研究收益已经成立。`ablation.json` 保留每类结果；不重新训练的分支消融也不能替代等预算重新训练对照。下一步检查关系 `T/Tᵀ` 响应空间对整体/低频模式的盲区，再增加真实动态耦合。

软体刚度减半/加倍的训练参数诊断中，最大 `||FᵀF−I||` 分别约 1.675/0.560；cable 弯曲/扭转刚度四分之一/四倍时，末段平均平方曲率分别约 0.00643/0.00152，与教师方向一致。这些是参数响应证据，不是独立泛化验收。

复现检查：

```bash
.venv/bin/python scripts/run_mixed.py verify
.venv/bin/python scripts/verify_mixed_runtime.py
.venv/bin/python scripts/run_mixed.py evaluate_frozen
```

重新生成/训练会更新对应数据和训练报告：`scripts/run_mixed.py generate`、`train`；参考数据哈希、配置、源文件哈希和 checkpoint 哈希均记录。当前单位/拓扑/材料覆盖之外的资产是研究输入，不属于已验收泛化域。
