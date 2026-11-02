# P0 状态与生命周期草案

这是 P1 冻结规格的输入，尚未实现统一状态类，也未通过快照重启验收。依据 v4.1 第 3.3 节和固定 Newton 源码，不添加新的材料模型或关节能力。

## 静态数据

场景包含稳定的 scene/object/entity 索引和拓扑版本；任意 ID 只用于分组与索引。真实 DOF、碰撞几何和关系不随 latent merge 改变。

| 字段 | shape / 单位 | owner 与语义 |
| --- | --- | --- |
| node_reference_position | `[N_node,3]` / m | 场景；原始参考位置，与本步候选分开 |
| body_mass/body_com/body_inertia | `[N_body]` kg / `[N_body,3]` m / `[N_body,3,3]` kg·m² | 场景；惯量与 COM 的本体坐标系必须明确 |
| relation_incidence | ragged incidence / 索引 | 场景；保留 tet、弯曲边、多节点接触和 joint 的所有参与块 |
| materials | 逐单元/面/边/段的 typed table | 场景；携带单位和有效字段 mask，不使用对象平均材料替代界面 |
| joint_reference | 两侧局部锚点、轴、结构 rest pose、驱动/限位参考偏置 | 场景；类型和行为来自 joint_scope.json |
| collision_geometry | mesh / analytic / capsule 等真实使用原语 | 场景；physical thickness、radius、margin、query gap、数值容差分列 |
| active/kinematic/masks | 各独立 DOF 的布尔值 | 场景；不把固定自由度伪装为极大质量 |

## 持久状态

| 字段 | shape / 单位 | 初始化、更新频率与恢复 |
| --- | --- | --- |
| node_x/node_v | `[N_node,3]` / m、m/s | 从合法初态初始化；接受整步后提交 |
| body_pose | `[N_body,7]` / m、无量纲 | translation + quaternion(x,y,z,w)；body origin 与 COM 分开；保持 SO(3) 合法 |
| body_twist | `[N_body,6]` / m/s、rad/s | 前三维 world COM 线速度，后三维 world 角速度；按冻结积分器恢复 |
| joint_angle_accepted / reference_branch | `[N_winding_dof]` / rad、圈数或等价分支 | 已接受展开角；候选从该分支求值，整步只提交一次；拒绝回滚 |
| rod constitutive history | 按启用模型的 joint/axis shape | 当前启用 Dahl 时需保存 kappa、sigma、dkappa 等真实历史；不得把迭代次数当物理时间 |
| contact material memory | stable feature IDs、切向锚点、坐标运输信息 | 碰撞/接触模块拥有；latest/sticky 语义分开；分离、重匹配、过滤变化按规则失效 |
| numeric warm start | 按关系槽保存 lambda、rho/penalty、C0 及对应单位 | 求解器拥有；与材料历史分层；重启恢复；教师查询按固定策略初始化 |
| clock/control phase | s、采样索引、剩余子步时间 | 整步原子提交；拒绝同时回滚时间和所有持久状态 |

当前 tet/膜弹性源码不依赖塑性、损伤等额外材料变量，不为其虚构字段。接触历史不能只引用会重排的数组位置；接触匹配的 owner 包含 CollisionPipeline，而不只是 State。

v215已实现的刚体控制器扩展见`rigid_caller_training.md`：`caller_target`、
`caller_phase`、`caller_align`与后端物理历史分开保存，接受后才提交，拒绝
回滚。调用者编辑朝向后的速度恢复必须明确使用原已接受物理姿态，不能使用
编辑后的输入姿态。已有原记录与组件检查，不代表完整数据/重启或原生任务已验收。

## 一步中的临时量

冻结 `s_t`、h、控制命令和参考历史；从合法状态起步。每轮重算候选状态相关残差、驱动/阻尼和必要接触，读取同一快照后融合提议，再按路径/预算接受。latent 每步清空；临时试探不得污染已接受历史。K 轮结束后，速度恢复、物理历史与材料历史评价通过整步检查后一次提交。

## P1 必须确定的内容

- 所有材料、接触和关节残差的方程、单位、评价时刻与符号。
- rod 历史和每种 matching 模式的精确字段、坐标运输与失效规则。
- ALM 数值量在新固定预算迭代中的公式、角色和教师初始化策略。
- 联合快照中哪些字段由 model、state、solver、collision pipeline 拥有。
- 候选多圈角的分支选择及每步 <π 条件；多圈、拒绝回滚与恢复的真实测试。
- 重启得到同一后续轨迹的验收；本轮重复运行 smoke 不能替代该验收。
