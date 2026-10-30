# 研究进度

总研究目标以 [v4.1 方案](plans/WorldParticle_VBD_Replacement_Plan_v4.1.md) 为准；跨类型共享模型等目标不变。用户已将初版完成明确为 [相关 VBD demo 的新模型推理效果验收](acceptance_v1.md)，严格研究指标保留为后续正式验收。状态更新时间：2026-10-30。

| 阶段 | 状态 | 证据与边界 |
| --- | --- | --- |
| P0 | PASS | 固定源码、环境/文件哈希、支持矩阵、状态草案；五类真实参考各运行两次；互操作与独立梯度桥接通过。只通过基础审计与运行复现验收 |
| P1 | RUNNING | 混合五类接地参考完成 240 步及 64/128 对照；完整参数、物理与历史契约未完成 |
| P2 | RUNNING | 节点力与局部块已有原型；新关系响应算子代数测试通过，完整 body/rod 6D 残差仍待接通 |
| P3 | RUNNING | tet 前缀防反转和粒子解析平面 guard；body 旋转/通用接触 DAT 尚未验收 |
| P4 | RUNNING | 首轮四类共享训练完成；旧结构 2 秒试验存在明显漂移，未通过效果验收，保留对照 |
| P5 | NOT_STARTED | 已有新结构设计与算子探针；未满足正式结构定型入口 |
| P6 | NOT_STARTED | 独立长期推进 |
| P7 | NOT_STARTED | 固定范围内刚体/关节完整行为 |
| P8 | NOT_STARTED | Rod 与附件 |
| P9 | NOT_STARTED | 复杂混合耦合及规模扩展 |
| P10 | NOT_STARTED | 冻结后正式替代验收 |

## P0 实际结果

- 输入：用户 v4.1 原文、本地 WorldParticle `b8e37b8`、本地 Newton `25298aea`。未修改 Newton 的 tracked 源码。
- 运行硬件：NVIDIA GeForce RTX 5090 D v2，24455 MiB；driver 595.71.05。两环境均为 Python 3.12.13；参考使用 Warp 1.17.0；训练侧 PyTorch 2.7.1+cu128、Open3D 0.19.0+1e7b174、FlashAttention 2.8.3。完整版本、CUDA 区分和 source hash 见 `configs/environment.lock` 与 `reports/P0_environment.json`。
- 新求解器 checkpoint：N/A。已有本地 fancy_fluid checkpoint 与配置已做内容哈希，未将其作为新目标的验证结果；见 `reports/p0_assets.json`。
- 代码身份：P0 脚本位于本研究提交；每次参考运行另保存 runner_sha256，目标配置保存 snapshot。`git log` 可定位包含本报告的实现提交。

| 官方 Example / 类别 | 规模 | 每次物理子步数 | 两次运行 | 第二次同步 frame p50 |
| --- | --- | --- | --- | --- |
| softbody_hanging | 1300 节点、3840 tet | 1000 | PASS，最终数组相同 | 22.621 ms |
| cloth_hanging，8×8 网格 | 81 节点、128 tri | 1000 | PASS，最终数组相同 | 297.501 ms |
| vbd_rigid_rigid_contact | 6 body、11 shape | 1800 | PASS，最终数组相同 | 62.595 ms |
| cable_bend_stiffness | 48 段、48 joint（含 root） | 5100 | PASS，最终数组相同 | 8.853 ms |
| basic_joints，VBD | 6 body、6 joint | 5000 | PASS，最终数组相同 | 34.398 ms |

每个 Example 保留原 test_final；检查器额外验证有限状态、刚体 quaternion、GPU 同步计时和重复最终状态。预设容差为 atol=1e-6、rtol=1e-5；实际最终数组最大差异均为 0。计时排除前三个 warmup frame、编译/构造和渲染；每帧含多个物理子步，不能误读为单物理步耗时。

**上述是确定性 smoke 配置的成本，不是生产预算 VBD 的公平性能基线。** 初次默认配置在部分场景更快，但刚体运行间有差异；两份结果均保存。后续性能结论必须比较匹配精度/模拟时长的生产配置，不得用本表的确定性开销人为放大加速倍数。当前有其他 GPU 工作负载，正式性能实验还需记录隔离条件。

`reports/p0_reference/summary.json` 为最终结果；完整本轮 worker 耗时合计约 281.2 秒，包含部分确定性内核首次编译。磁盘保存最终状态快照与日志，不是完整训练轨迹；完整轨迹大小在 P1 数据 pilot 中测量。

## 保留的失败与修复

1. `reports/p0_reference_initial/`：默认顺序的软体、布料、rod 可重复；刚体单次官方检查通过，但跨运行 body_qd 最大差异约 0.03336，未通过预设重复性检查。关节检查器未正确传参，错误日志与旧 runner 已保存。
2. `reports/p0_reference_global_determinism/`：全局 Warp RUN_TO_RUN 会因窄相诊断中的 consumed-return atomic_max 而编译失败，未声称该配置可用。
3. 最终修复：检查器修正 basic_joints 参数传递；通过构造适配器向真实 SolverVBD 和 CollisionPipeline 注入各自公开的确定性参数，使用原数学、原迭代数、原 test_final。既不修改 Newton 源码，也不放宽验收阈值。

## 其他已验证项

- `reports/p0_plan_probes.json`：原 token 合并的序号依赖已复现；v4.1 同步失稳反例能量 3.75→8.4375 已复算；稠密追踪内存数字只是数组尺寸计算。
- `reports/p0_torch_warp_bridge.json`：实际 CUDA 内存指针共享、非默认流、独立非线性 Warp kernel 经显式 autograd 桥接的前后向通过；有限差分最大误差约 1.09e-4，小于冻结的 1e-3。该结果不代表 VBD/DAT 自动可微。
- `docs/source_audit.md`、`docs/capability_matrix.csv`、`configs/joint_scope.json`、`docs/state_schema_draft.md`：保存类型/参数、柔顺语义、控制时刻、完整状态历史与 DAT 条件的源码证据和待验证项。

## P1 可以开始的依据及边界

五类最小参考可运行且可重复，实际环境和源码已锁定，现有实现与目标的差异已有明确记录，满足 P0 基础入口条件。P0 PASS 不表示教师充分收敛、全关节行为通过、数据已生成、共享模型已训练、几何已证明或性能达标。

下一项工作以 demo 清单推动所需的物理契约、数据和共享训练：先明确每项实际 VBD 模式、参考运行、关键任务量和替换入口，再从小型软体/布料、单关节和短 rod 建立所需基线。进入训练前完成相关离散目标和状态生命周期验证；完整严格实验按正式验收计划推进，不全部前置为首个 demo 原型的门槛。

## 2026-10-30：首轮共享模型闭环

用户授权开始模型设计、pilot 数据和共享训练。已按 [首轮结构与数据契约](pilot_v1_design.md) 在明确受限的无接触、零阻尼范围内打通原型；各正式阶段仍保持 RUNNING，不用 pilot 通过代替完整阶段验收。

- 数据：32 场景、1536 转移；每类 6 train / 1 validation / 1 test，完整场景隔离。物理步长 1/120 s，轨迹 0.4 s。生成约 14.93 s，数据文件合计 393869 bytes。逐文件 hash 和教师局部收敛检查见 `reports/pilot_v1/data_manifest.json`。
- 模型：352536 参数，类型 tokenizer/head＋材料关系＋FiLM＋共享层次 encoder/decoder＋K=2 局部物理融合。训练 1600 步约 105.85 s；按验证集选择第 600 步的同一份 checkpoint，路径 `checkpoints/pilot_v1/shared.pt`。
- 检查：非零 head 下重排/批次隔离、固定 DOF、有限前后向、节点弹性方向导数和内力平衡、tet 中间反转反例均通过。
- 独立推理：阻止 Newton 导入，毒化未来教师状态对照；四类均独立完成 48 步，没有拒绝或非有限数。所有类型使用相同 checkpoint。

| 留出参数场景 | 学习融合轨迹 RMSE/L | 仅局部物理基线 RMSE/L |
| --- | --- | --- |
| 软体 | 6.68% | 42.21% |
| 布料 | 5.50% | 29.38% |
| 简单关节 | 1.62% | 26.10% |
| rod | 3.11% | 12.14% |

L=0.4 m。基线是相同两个同步局部更新，不能当作生产 VBD 的性能对手。这些数字是 pilot 的误差测量，不是擅自新增的官方 demo 通过门槛。并排 GIF、终帧图和全部指标位于 `reports/pilot_v1/`。

下一轮：延长 rollout 并控制累计漂移，完善 body/rod 的本构/惯性与历史契约，接入最小官方 demo 的新模型替换接口；接触能力需单独实现和验证。当前 51 项候选 demo 仍未标为模型通过。

## 2026-10-30：按用户要求改为混合 demo 驱动，并重新设计

最新执行顺序覆盖上文的下一轮安排：先在同一场景包含关节、自由刚体、软体、布料、cable 及地面，验证各自接地与材料/摩擦参数响应，定型新结构；再扩展官方 demo、动态物体耦合、自接触和新增研究 demo。交付形式为静态资产＋物理参数→原生实时推理窗口。用户明确要求重新设计结构和约束，不能把旧 pilot 扩容当成最终架构。

- 设计：[architecture_v2.md](architecture_v2.md)。主候选为完整离散残差驱动、关系 Jacobian 分配的两层学习响应。细关系旁路保留，粗层传递耦合响应；运动学、物理定律、数值接受、几何可行与历史提交分层。
- 算子原型：`src/wp_vbd/response_operator.py`，103917 参数。CPU/GPU 检查任意网络权重下 R=0 时更新精确为零、对称响应、分量隔离、重排、虚功、成对学习修正的反力与力矩、固定 DOF、有限前后向。证据在 `reports/architecture_v2/`。这是代数原型，未训练、未接通整个新求解器，不宣称完整稳定性或守恒。
- 混合静态资产：`assets/live/mixed_ground.json`。28 particle、7 body、7 joint；同一场景包括真正的自由刚体及固定＋转动关节机构。新增 fixture 与脚本均在 WorldParticle 研究仓库，未修改原 Newton tracked 源码。
- VBD 离线参考：240 步、2 s，64/128 迭代；最大粒子位置差/L ≈5.64e-6，body 差/L ≈7.15e-6。独立检查五类均进入各自接地激活带，最小物理表面高度为正，min detF≈0.724。记录和真实开窗截图见 `reports/mixed_v2/`。仅通过这一份混合参考检查，尚非新模型接管或完整教师验收。
- 旧结构长轨迹试验：40 个场景、9600 转移、3200 训练步约 448.5 s；同一权重独立完成五类 240 步，但留出 RMSE/L 约 13%–56%，滑动布运动量错误。`reports/live_v2/evaluation.json` 明确标质量未接受；保留为重设计对照，不继续扩大旧结构的数据规模。
- 窗口基础设施：静态 OBJ/tet 网格/rod/机构资产、物理参数编辑后应用重置、原生 ViewerGL、鼠标外力、CUDA graph 已打通。学习窗口禁用完整 VBD 构造及 step，不读教师轨迹；`reports/live_v2/runtime_verification.json` 是执行层检查。旧窗口并非新结构混合推理验收，详见 [live_assets.md](live_assets.md)。

保留的新增失败：低刚度教师的 2 秒 tet 反转、旧结构长期漂移、确定性 PyTorch 索引广播/capture 问题和不区分量纲的初始 FP32 对照阈值。数据合法性检查、确定性排序归并及逐字段运行容差的修正均记录，未覆盖用户重跑产生的 `reports/pilot_v1/` 修改。

下一项实现：把混合 fixture 的统一节点/刚体/rod 状态、完整残差与 6×6 块接入新响应算子，完成 body/rod 接地旋转路径和有界数值接受；少量混合参数成对验证后训练这个新结构。全量官方 demo、自接触与大规模生成仍排在该验收之后。
