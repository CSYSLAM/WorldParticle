# 全量 VBD demo 训练推进

用户要求覆盖固定 Newton 的全部相关 VBD demo，已有四个场景只保留为回放样本，不能作为研究收尾。清单仍为 `configs/vbd_demo_inventory.json` 中的 51 项，不因关节、接触或耦合困难删掉案例。

实时状态由以下命令从实际记录生成：

```bash
.venv/bin/python scripts/audit_training_coverage.py
```

结果在 `reports/all_demo_training_progress.json` 和同名 CSV。`trained` 只认训练器实际抽样计数；采样成功、数据校验通过、原版终态检查通过均不自动增加训练或推理验收计数。`--require-trained` 在仍有未训练 demo 时返回非零。

## 本轮推进的依赖

上一轮剩余场景的共同缺口不是数据加载器里少几个文件名。默认关节采用 compliant ALM，部分 rod/cable 含 Dahl 物理历史，接触可能有跨步匹配状态，混合示例还会在一次帧调用里切换多个求解器/视图。只有位姿、速度和帧级快照无法确定这些场景的后续演化。

新增的离线采样入口在每个真实 `SolverVBD.step` 调用前后记录，而不是拿帧差伪装成物理子步：

```bash
.venv/bin/python scripts/collect_official_substeps.py --frames 120
```

整批监督入口是 `.venv/bin/python scripts/run_all_demo_collection.py`。配置 `configs/all_demo_collection.json` 固定串行 GPU、20 GiB 输出和 2 小时监督预算，自动保留旧尝试、补采缺失字段、做完整性校验及更新实际训练计数；不擅自启动尚未获准的数据训练。任务状态和 PID 在 `reports/official_substeps/collection_job.json`。达到预算会保留数据和失败状态，不把部分结果当作整批完成。

保留原始 `Example.step`、外力、控制、资产、时间步、迭代数、摩擦和自接触；只关闭构造时的 CUDA 捕获，使 Python 能观察每次真实调用。参考侧仍使用固定 Newton 环境和单独的 MuJoCo 3.16 覆盖目录，串行执行。

每个 solver slot 单独保存静态模型、材料、锚点、惯量、rest 数据及配置。每次调用分开记录 `input`、`control`、可变模型输入、`aux_before`、`output`、`aux_after`、调用前后接触及可见的匹配状态。Dahl 的 sigma/kappa/dkappa、ALM 的 lambda/rho/C0/penalty、驱动与限位乘子、累计角、previous pose 和重置标记均保留。自接触记录实际 VF/EE 候选行及计数，检查容量溢出；不关闭难处理的碰撞。

输出采用分块、内容去重的 NPZ，保留整数 ID 和 ragged 接触尺寸，无需 pickle。每块、静态数据和生成代码均记录内容哈希。读出的输入与输出互不别名；修改源数组不会污染已记录样本。失败及部分轨迹保留，`--retry-failed` 先归档旧尝试再重采。

这些新 trace **仍不直接获准训练**：还需要验证外部耦合调度、完整重启、训练状态转换及对应新算子。多个 VBD 调用可能属于同一个耦合时间步，`physical_vbd_calls` 是调用数，不把不同 solver slot 的 dt 相加冒充全局模拟时长。120 帧是此次全量数据准备窗口，不等于每个原版任务都已完成或其控制周期已充分覆盖。

## 已实现的局部算子

`src/wp_vbd/joint_history.py` 区分三种生命周期：

- compliant ALM 数值乘子在有界内部候选中更新；其有限材料固定点是 `lambda = K*C`，不能把它当作理想硬约束。
- Dahl 的物理记忆在整步接受后只更新一次，内部候选读取同一冻结起点。禁用、零材料、重置、twist 跨分支及方向死区分别遵循固定源码。
- 关节累计角按先前已接受的分支展开，不能每步重新截断到主值。

更新函数返回独立张量；丢弃试探不会改变已接受状态。135 个 ALM 数值例、133 个 Dahl/累计角例已与固定版本的独立 Warp 函数对照。实际 Dahl cantilever 的 60 个原版子步也通过记忆 finalizer 对照，包含非零历史。

`src/wp_vbd/rod_rows.py` 实现六维 rod 关系的几何、本构残差、正 GN 自块、自动 rho、阻尼和冻结 Dahl 应力。它是局部力学模块，不是完整 VBD，不包含完整求解循环。两端使用同一关系分配反力和力矩；数值 dual 的候选与物理记忆的提交分开。

在两个原版 cable 场景的 420 个实际关系状态上，与固定 Newton 局部内核的 CPU 对照通过；力/力矩最大绝对差分别约 `4.3e-7` 和 `9.5e-5`。自动 rho、内部合力/力矩、正定度量及加入非零 COM 偏移后的 FP64 势能方向导数检查通过。当前几何域排除近反平行切线；不能据此宣称所有 rod 折叠姿态或完整 GPU 步进已通过。

对照曾发现约 `0.032 N` 的偏差。定位为 FP32 下等价四元数旋转多项式的舍入差异，经 `1e6` 刚度放大；新模块保留固定 Warp 的几何计算约定和 body origin，COM 作为显式偏移。该修正只作用于新模块，没有修改旧模型的数学路径或已验证权重。

## 检查命令与尚未完成的接入

```bash
.venv/bin/python scripts/collect_official_substeps.py \
  --only vbd.example_cable_bend_stiffness vbd.example_cable_dahl_hysteresis \
  --frames 6 --output .local/official_substeps_smoke \
  --reports reports/official_substeps/smoke --retry-failed
.venv/bin/python scripts/verify_reference_tape.py
.venv/bin/python scripts/verify_joint_history.py
.venv/bin/python scripts/verify_dahl_tape.py
.venv/bin/python scripts/verify_rod_rows.py
.venv/bin/python scripts/validate_substep_tapes.py
```

局部算子检查不能替代完整学习步进。下一项需要把独立的数值状态、物理历史和 body-origin 表示接入共享模型、CUDA 重放、训练展开、拒绝回滚与原生窗口，再逐 demo 产生真实训练抽样记录。一般刚体接触、驱动/限位、VF/EE 连续运动保护、多求解器反力接口仍须逐项实现和验证。保持所有 51 项在清单中，只有实际参与优化才计入“已训练”，只有完整新模型推理结果经过复核才计入“验收通过”。
