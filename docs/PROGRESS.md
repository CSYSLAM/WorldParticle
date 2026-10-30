# 研究进度

总研究目标以 [v4.1 方案](plans/WorldParticle_VBD_Replacement_Plan_v4.1.md) 为准；跨类型共享模型等目标不变。用户已将初版完成明确为 [相关 VBD demo 的新模型推理效果验收](acceptance_v1.md)，严格研究指标保留为后续正式验收。状态更新时间：2026-10-30。

| 阶段 | 状态 | 证据与边界 |
| --- | --- | --- |
| P0 | PASS | 固定源码、环境/文件哈希、支持矩阵、状态草案；五类真实参考各运行两次；互操作与独立梯度桥接通过。只通过基础审计与运行复现验收 |
| P1 | NOT_STARTED | 下一阶段：冻结离散目标、教师收敛、单位/材料、完整历史及独立物理指标 |
| P2 | NOT_STARTED | 同步局部物理分支、关节历史与稳定化 |
| P3 | NOT_STARTED | 独立几何层、覆盖矩阵与运动可达性 |
| P4 | NOT_STARTED | 首次跨类型共享训练与训练内 DAT |
| P5 | NOT_STARTED | 条件化、参数响应与结构定型 |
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
