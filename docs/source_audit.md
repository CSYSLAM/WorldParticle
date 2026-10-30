# P0 源码审计

目标：[v4.1](plans/WorldParticle_VBD_Replacement_Plan_v4.1.md)。状态：源码审计已落盘；阶段结论以 `PROGRESS.md` 和实际报告为准。以下源码证据限定于固定 commit，不能自动推广到之后的 main。

| 来源 | 固定源码 | 许可证与说明 |
| --- | --- | --- |
| WorldParticle | `b8e37b854f2af3fc9bfd7fc150cfc01cba4a092e`，当前研究分支的原始基线 | MIT，根目录 `LICENSE` |
| Newton | `25298aea1691e060c86f95e8d2b773c898c006d3`，`/home/oem/code/engine/newton` | Apache-2.0，根目录 `LICENSE.md` |
| Warp | wheel `1.17.0` | Apache-2.0；官方 tag `v1.17.0` 解引用为 `f4c57f26f1e3936a89afd283e39fcabf6d548dc7`；这是 release 对应源码，不冒充已证明 wheel 的精确构建 commit |
| PyTorch | 实际运行 `2.7.1+cu128` | 实际源码 commit 从 `torch.version.git_version` 记录在环境报告 |

精确文件哈希见 `configs/environment.lock`。Newton 的 pyproject 声明 `1.8.0.dev0`，现有 editable 安装的 metadata 报 `1.7.0.dev0`；实际 import 路径和 git SHA 已单独记录，不用 metadata 版本代替源码版本。

## 功能—源码映射

下表 `newton/…` 指 Newton 仓库内路径，其余模型路径指本仓库。没有声明完整 VBD 可微。

| 功能 | 文件 / 函数 | 输入、输出与单位 | 可微边界 / 限制 / 检查入口 |
| --- | --- | --- | --- |
| WP 状态入口 | `trajectory_model.py::TrajectoryModel.forward` | `[N,3]` 或等粒子数 `[B,N,3]` 位置速度，粒子和边界特征；输出位置速度 | 不是异构 ragged state；P4 需要新接口 |
| 外力预测 | `models/particle_network_cross_attn_feat.py::integrate_pos_vel` | `v+=h*a`，`x+=h*(v_old+v_new)/2` | 参数名 external_force 实际直接作加速度，替代默认 gravity；不能直接接收 Newton 的牛顿力 |
| WP 两种输出分支 | 同文件 `forward/compute_new_pos_vel` | velhead=True 独立修正 x、v；False 时跳过预测积分并从位移恢复速度 | 删除 velocity head 不等于仅改 velhead=False；P1/P2 必须按冻结积分器重新接线 |
| 局部特征 | `models/super_particle_layers.py::LocalFeatureExtractor.forward` | Open3D radius search、空间/边界/参考拓扑 continuous conv | 搜索集合有离散边界；支持 batch row splits，不代表已支持多类型关系 |
| 层次编码 | `models/cross_attn_feat.py::_forward_impl`；`models/layers/attention.py::MultiHeadAttentionWithTOME` | 当前分辨率自注意力后合并；逐层生成 coarse latent 与位置 | 每轮重算；先完整 self-attention 再 merge；未实现同对象/同类 DOF 约束 |
| 合并 | `models/layers/merge.py::k_partite_soft_matching/merge_source` | 余数分组、稠密 A×B 相似度、稠密追踪矩阵 | 分组依赖输入序号；匹配在 no_grad 下；weighted aggregation 可微；`p0_plan_probes.json` 已复现顺序依赖 |
| WP 解码 | `models/super_particle_layers.py::SuperParticleDecoderLayer.forward` | 原分辨率查询 coarse token，随后默认执行原分辨率 self-attention | 仍有二次注意力计算；FlashAttention 不消除 merge_source 的稠密存储 |
| WP 训练与权重 | 当前 tracked Python 文件与本地 `checkpoints/` | 原仓库是 checkpoint inference wrapper；本地有既有 checkpoint | 没有原始 training_step/optimizer/rollout 训练入口；后续训练属于重新实现；旧实验不计入新求解器验收 |
| Newton 预测 | `newton/_src/solvers/vbd/particle_vbd_kernels.py::forward_step` | `v_new=v+h*(g+f/m)`，`inertia=x+h*v_new`，SI | ACTIVE / inv_mass=0 单独处理；与 WP predictor 离散规则不同 |
| 软体本构 | 同文件 `evaluate_volumetric_neo_hookean_force_and_hessian` | 每 tet 的参考 Dm、Lamé μ/λ、阻尼、dt；输出该顶点力与 3×3 块 | 稳定 NH 使用内部 `lambda_nh=lambda_lame+mu_lame`；模块关闭 backward |
| 布料 | 同文件 `evaluate_neo_hookean_membrane_force_hessian/evaluate_dihedral_angle_based_bending_force_hessian` | 三角面参考度量/面积、面内参数、边弯曲角/参数；输出局部力和块 | 逐面/边关系，不能只保留两粒子空间边；模块关闭 backward |
| 同步与着色更新 | `solver_vbd.py::_solve_particle_iteration/_solve_rigid_body_iteration` | 上游按 color 依次更新；刚体 6×6 局部解并更新对偶量 | 新同步快照更新是另一种迭代法，不能直接调用这些完整 sweep 充当局部算子 |
| 刚体关节 | `rigid_vbd_kernels.py::evaluate_joint_force_hessian`；`solver_vbd.py::_init_joint_constraint_layout` | maximal body pose、局部锚点/轴、材料/驱动/限位与数值状态 | 当前默认 compliant ALM；k 是有限物理刚度，rho 是数值度量，lambda 表示反应；详见 joint_scope.json |
| 多圈角 | `rigid_vbd_kernels.py::_unwrap_hinge_angle`；`solver_vbd.py::_initialize_rigid_bodies` 相关初始化路径 | 当前 principal angle 与上一接受角；得到相容展开分支 | REVOLUTE 和单角 D6；相对单步转角包含预测/修正必须 <π；不能从姿态快照重建全部历史 |
| Rod | `builder.py::add_rod/add_joint_rod`；`rigid_vbd_kernels.py::evaluate_joint_force_hessian` | 每段 SE(3)，局部 +Z 材料切线；stretch/shear [N/m]、bend/twist [N·m/rad] | 标量参数是每关节离散系数；Rod 材料/截面自动离散另审计；Dahl 历史不能丢失 |
| 附件 | `particle_vbd_kernels.py::accumulate_body_particle_attachment_force_and_hessian` 及刚体对应分支 | 粒子绑定 body-local 点；stiffness、damping、双侧状态 | 柔顺平移附件，不是零偏移硬绑定；两端均须由本 SolverVBD 积分 |
| 接触力 | `solver_vbd.py::_export_contact_forces`；`rigid_vbd_kernels.py::compute_rigid_contact_forces` | 最后候选上的 body-body / rigid-soft 接触 wrench | 不输出 soft self-contact；新网络/DAT 改变运动后不能用该解析量冒充整步总冲量 |
| 柔性 DAT | `particle_vbd_kernels.py::apply_planar_truncation_parallel_by_collision/apply_truncation_ts` | 检测参考、累积位移、完整 VT/EE、gamma；接受后的位移 | 表面自接触路径；该入口无 tet 体积约束，不能声明已覆盖防反转 |
| 刚柔 DAT | `solver_vbd.py::_init_rigid_penetration_free/_penetration_free_truncation`；`rigid_vbd_kernels.py::apply_rigid_soft_truncation/apply_body_truncation_ts` | 双侧检测参考与累积提议，rigid COM 与旋转表面运动界 | 要求 owned pipeline；同次接受约束双方；kinematic body 不由该截断器限制 |
| 旋转路径认证 | `rigid_vbd_kernels.py` rigid trajectory truncation；`interval_arithmetic.py` | 曲线 signed distance / 区间保守界 | 默认采样二分不能认证完整旋转弧；interval path 开关单独验证；上游 returning-arc 测试可复用 |
| 接触与历史 | `solver_vbd.py::_snapshot_rigid_contact_history/reset`，`CollisionPipeline` matching | 跨帧 contact ID / material anchors 与 solver lambda 分开拥有 | 默认 rigid_contact_history=False；sticky/latest 有不同记忆语义；重置/恢复须覆盖 pipeline 和 solver |
| Torch/Warp | Warp `from_torch/to_torch/stream_from_torch` | 同设备兼容布局可以共享 storage；流与对象 owner 必须显式管理 | `check_torch_warp_bridge.py` 测实际非默认 CUDA 流、内存别名、独立可微 kernel 与有限差分；不证明 VBD/DAT 可微 |

## P0 材料与离散量映射草案

- 软体：连续 E、ν 可换算为 `mu=E/(2*(1+nu))`、`lambda=E*nu/((1+nu)*(1-2*nu))`，但支持范围和退化界须在 P1 冻结。参考体积在 tet 算子中显式参与；不能再重复乘一次体积。
- 布料：固定代码有膜本构和独立 dihedral 弯曲。`tri_ke/tri_ka/edge_ke` 不能直接都标为三维 Young 模量；P1 核对每项能量、面积/厚度因子、阻尼与离散单位后冻结。
- Rod：显式传入 add_rod 的 stretch/shear/bend/twist 是每关节离散刚度。若从材料/截面生成，须核对有效长度、接口与轴；本轮不把 E、EI、GJ 和离散 k 直接等同。
- 刚体：惯量在本体坐标系描述，位置可能是 body origin，速度与外力 wrench 以 world COM 为参考；`body_qd` 前三维线速度，后三维角速度。
- 关节/附件：有限 k、c 定义加载偏移。默认 ALM 的 rho、lambda、稳定化和保留率属于数值状态；收敛和热启动策略在 P1 独立固定。

以上是源码映射，不是完成材料曲线或时间步收敛的证据。

## DAT 运动预算与几何覆盖

当前刚柔实现每侧每个有效检测区间的全局保守界为 `0.5*gamma*min_query_radius`，其中 query radius 来源是 pipeline gap + 最小粒子 radius + 最小 shape margin。刚体用 `|dx|+|angle|*bounding_radius` 控制表面点运动。参考仅在对应检测刷新后重置；查询参数在构造时捕获，改参数需重建相应状态。

该预算会限制远离软几何的动态 body/particle。`newton/tests/test_solver_vbd.py::test_rigid_dat_collision_frequency_budget` 专门覆盖自由飞行被截短的场景。P3 必须分开冻结 K_net、J_detect、几何重试和 h。

当前仅有实现入口与上游测试证据；本项目还没有对任一组合给出 `PROVED_UNDER_CONDITIONS`。刚刚、rod 有限半径、自接触、外部规定运动、初始穿透、四面体反转和对外时间插值分别列为待验证。检测缓存溢出不能继续声称安全；缓冲最大值与实际候选计数须同时记录。

## P0 验证命令

```bash
uv --cache-dir /tmp/worldparticle-p0-uv run --no-sync --offline --project /home/oem/code/engine/newton python -B /home/oem/code/worldparticle/scripts/smoke_reference.py --device cuda:0
uv --cache-dir /tmp/worldparticle-p0-uv run --no-project --python /home/oem/code/worldparticle/.venv/bin/python --offline python -B scripts/verify_plan_assumptions.py
uv --cache-dir /tmp/worldparticle-p0-uv run --no-project --python /home/oem/code/worldparticle/.venv/bin/python --offline python -B scripts/check_torch_warp_bridge.py
```

官方 Example 类的数学和验收方法保持原样。检查器通过临时构造适配器，仅向真实 `SolverVBD` 和 `CollisionPipeline` 传入各自公开的确定性参数，构造后立即恢复模块别名。设置全局 Warp 确定性在当前版本会触发 narrow phase 诊断用 consumed-return atomic_max 的代码生成错误；失败报告单独保存，不能将该配置标为可用。

计时采用 GPU 同步，编译/构造与步进分开。五个 smoke 场景不足以覆盖全部关节、机器人能力或复杂碰撞，更不构成生产性能或无穿保证。

## 理论入口与证据边界

- [WorldParticle v4](https://arxiv.org/html/2605.15305v4)：原始架构与逐类别训练；跨类别共享是本项目新增目标。
- [DAT v1](https://arxiv.org/html/2604.15513v1)：尤其反转和曲线旋转路径条件。论文的能力不自动等于当前 Newton 的覆盖。
- [VBD](https://doi.org/10.1145/3658179) 与 [AVBD](https://doi.org/10.1145/3731195)：源码采用的算法背景；P1 冻结方程时继续逐项核对。
- 固定源码和上述论文是不同证据。源码审计不构成新同步法收敛、刚度外推或两倍加速的证明。
