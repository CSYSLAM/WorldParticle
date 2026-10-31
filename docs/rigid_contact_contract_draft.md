# 刚体接触接入契约草案

状态：局部算子已验证，完整学习步进尚未接入。固定 Newton `25298aea1691e060c86f95e8d2b773c898c006d3`；首个目标是原版 `vbd.example_vbd_rigid_rigid_contact` 的六种形状和原始容器，不替换成简化落箱场景。实现入口为 `src/wp_vbd/rigid_contact_rows.py`，证据为 `reports/rigid_contact_rows_v1/verification.json`。

## 物理量与数值量

当前默认刚体采用有限材料的 compliant ALM。物理输入包括质量/惯量、形状及表面几何、接触 ke/kd、摩擦 μ 和表面速度。成对材料 ke/kd 取算术均值，μ 取几何均值。数值 normal/tangent rho、C0 稳定化、乘子、conditioning 和迭代预算分别记录，不能把数值预算差异学成材料。

接触 normal rho 来自 inverse-Delassus 支持，不能套用 rod 的 `max(support, 9K)`。tangent rho 为 `max(tangent_support, min(normal_rho, structural_support))`。当前模块只实现该策略，实际支持和源 conditioning 的装配仍待接入。接触法向 dual 先进行有限柔顺更新并投影非负，再以新法向力约束 tangent dual 的 Coulomb 圆盘；tangent dual 不乘法向材料缩放。

## 几何、时刻与力矩

body pose 存 origin，速度为世界 COM twist。每条接触携带两个 owner、局部 skeleton point、局部 surface offset、世界单位 normal、margin、当前有效 penetration、成对材料和 surface velocity。静态 shape 用固定 world 几何表示，仍保留反力以便核验。

物理步起点冻结 previous pose 和 C0。法向接近阻尼来自 skeleton 点的法向相对速度；摩擦来自旋转后 surface 点的切向相对位移和 surface velocity。两者的力臂分别计算到 COM，不能把胶囊/球的有限半径摩擦作用到 skeleton 点。数值稳定化使用 `C_n - alpha*C0_n` 与 `(1-alpha)*C0_t`，不是材料阻尼。

算子返回两侧真实力/COM 力矩、各自 6×6 正度量，以及 normal/surface 两套相对点 Jacobian；后者用于稀疏跨体耦合和关系消息。Coulomb 滑动分支的正度量并非精确势能 Hessian。任意冻结接触点并不自动给出严格总力矩抵消；目前只对有效表面点重合的构型检验全局力矩，并保留有限穿透/陈旧法向导致的力矩误差问题。

## 候选与状态生命周期

允许调用独立碰撞几何和渲染接口；完整 SolverVBD 构造/step/补迭代/回退仍禁止。原版 demo 每个物理子步查询的 shape 类型、margin 与 collision filter 必须保留。

固定容量的候选数组须包含有效位和真实 owner。容量溢出、非有限几何、非法索引与不可行更新必须可观测，不能截掉接触或继续推进。局部行的 PASS 不证明候选完整，也不证明冻结接触平面足以保护整个旋转路径；跨更新的新接触、运动包络和连续可行性仍需实现。

数值乘子只在已接受步提交。默认首个 demo 的 contact history 为 false，依然需要完整的步内状态；后续持久 warm start 必须按 source buffer ID、contact generation、match generation/index 及 reset mask 匹配。仅按数组行号或 body pair 恢复会把一处接触的摩擦状态赋给另一处接触。快照、拒绝回滚、teleport/reset 和重启均需覆盖这些字段。

## 图与训练边界

动态 contact 只连接真实活跃的物体对。多个独立物体接触同一个静态容器时，world/地面不能成为跨物体传消息的公共中转点。候选 padding、已分离接触和零刚度行不能产生力、度量或通信。只有真实 body-body 接触才更新交互分量和共同接受预算。

下一步先验证当前候选→几何/材料→残差/跨体度量→关系消息→受限提议→原子提交的完整链路；包括同批次隔离、静态 world 隔离、接触启停、溢出、旋转表面摩擦和完整状态重启。随后生成同 h 的参考收敛对照，再纳入共享训练并运行原版完整时长及终态断言。当前 720 行 CPU 内核对照和局部正度量检查不能替代这些检查，新增训练 demo 数仍为 0。
