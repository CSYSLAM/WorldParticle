# 全量 VBD demo 训练推进

用户要求覆盖固定 Newton 的全部相关 VBD demo，已有四个场景只保留为回放样本，不能作为研究收尾。清单仍为 `configs/vbd_demo_inventory.json` 中的 51 项，不因关节、接触或耦合困难删掉案例。

最新共享层次结构见 [architecture_v5_unified.md](architecture_v5_unified.md)。全部51项都在 `reports/all_vbd_integration_v20/registry.json` 和 CSV 中登记为训练目标，按已有基础适配、接触/关节、接触历史、自接触、外部交换五组推进。新v20权重的实际训练计数见 `reports/shared_hierarchy_v20/training_coverage.json`：当前为5/51，加16条五类自定义混合训练回放。新模型不能继承旧网络的训练覆盖或任务验收。

新结构覆盖审计命令：

```bash
.venv/bin/python scripts/audit_training_coverage.py \
  --training-report reports/shared_hierarchy_v20/training.json \
  --output-prefix reports/shared_hierarchy_v20/training_coverage
.venv/bin/python scripts/build_all_vbd_training_registry.py \
  --coverage-report reports/shared_hierarchy_v20/training_coverage.json
```

历史结果：51/51份原始trace完整，旧v10有10/51项参与训练；v10新阶段完成160次优化，v11是保持神经权重不变的算子原型。完整任务结果、窗口命令及教师预算问题见本文后半部分，不将这些阶段合并成全量验收通过。

架构重设计说明：这里的10/51是旧网络的历史训练覆盖。新的 v17/v18 共享网络替换了旧 response 的推理职责，当前有效训练语料只有一个官方曲杆 demo 加五类自定义混合场景；不能继承为已训练10项。新设计、失败和同预算消融见 [architecture_v3_protected.md](architecture_v3_protected.md)，实际结果分别在 `reports/shared_protected_v17/`、`reports/shared_inverse_v18/`。全量 trace 不等于新结构的合格教师或训练覆盖。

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

整批监督入口是 `.venv/bin/python scripts/run_all_demo_collection.py`。配置 `configs/all_demo_collection.json` 固定串行 GPU、20 GiB 输出和 2 小时监督预算，自动保留旧尝试、补采缺失字段、做完整性校验及更新实际训练计数。训练接入仍需满足对应场景的物理状态和算子契约。任务状态和 PID 在 `reports/official_substeps/collection_job.json`。达到预算会保留数据和失败状态，不把部分结果当作整批完成。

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

局部算子检查不能替代完整学习步进。以下记录后续的实际接入；一般刚体接触、驱动/限位、VF/EE 连续运动保护、多求解器反力接口仍须逐项实现和验证。保持所有 51 项在清单中，只有实际参与优化才计入“已训练”，只有完整新模型推理结果经过复核才计入“验收通过”。

## 六个原版 cable 场景的共享历史模型

当前 51/51 原版场景的 feature-set 3 物理子步 trace 已通过完整性检查，证据是 `reports/official_substeps/integrity.json`。这不等于 51 项已进入优化。

新增 `rod_compliant_alm_v1` 物理契约接入 `MixedSolver`，使用同一套 109332 参数的关系网络、材料 FiLM 和 coarse gain；不按 demo 切换权重。契约选择物理关系算子，demo 名只用于入口清单及数据记录。它只接收无接触、单一 owned rigid integration 的 FREE/ROD 场景。当前增加 bend stiffness、bend/twist analytic、Dahl hysteresis、Michell threshold、torsion material mapping、twist transfer 六项。

状态显式携带 origin 位姿、COM 线速度、世界角速度、ALM dual、Dahl kappa/increment/stress、previous pose 及 reset。数值乘子在固定四次展开中更新；物理记忆只在整个子步被接受后提交一次。拒绝会同时恢复位姿、速度和全部历史；保存/重启和 CUDA 重放都复制完整状态。外力/力矩和当前固定端控制是输入，未来标签不参与推理。

每个展开用稀疏局部 6×6 度量与最多六列的 rod 粗空间，五档固定候选；没有全局收敛循环和 VBD 回退。粗空间由资产拓扑、固定端及 rest 几何构造，含梁弯曲、轴向与扭转模式。细长杆的粗 Gram 直接在 FP64 累加正项，局部 6×6 求逆也在 FP64，避免先做 FP32 大刚度相减所引入的批次形状敏感性。

新增每项四份完整参数 episode：1.0/1.25 用于训练、0.8 用于验证、1.1 完全留出。实际参考侧修改物理刚度并调用模型属性刷新，保持原版控制与数值预算。bend stiffness 记录完整 480 帧/8 秒，Dahl 记录 840 帧/14 秒以覆盖卸载和稳定；其余四项当前为 120 帧/2 秒，尚不能宣称其更长解析任务全部通过。旧场景回放保留，合计 36 train、12 validation、12 test。

```bash
.venv/bin/python scripts/prepare_history_training.py --generate
.venv/bin/python scripts/verify_history_runtime.py \
  --config configs/shared_history_v9.json \
  --checkpoint checkpoints/shared_history_v9/shared_strict.pt \
  --report reports/rod_history_v9/verification.json
.venv/bin/python scripts/run_mixed.py train --config configs/shared_history_v9.json
.venv/bin/python scripts/finalize_official_checkpoint.py \
  --config configs/shared_history_v9.json \
  --output-config configs/shared_history_candidate.json
.venv/bin/python scripts/evaluate_history_suite.py --include-legacy \
  --config configs/shared_history_v9.json \
  --checkpoint checkpoints/shared_history_v9/shared_strict.pt
```

训练阶段使用两步展开、共享梯度存储及先覆盖全部训练 episode 的抽样策略；只有 `optimizer.step()` 成功后才增加对应场景计数。运行中的 `training.json` 每 20 次更新保存进度，最终仍按验证集选择权重。评估默认覆盖六项的原参数及留出材料完整 episode，并用完全同一份 checkpoint 运行旧场景回放。

已保留一次实际失败：首次训练在完成 28 次更新后，Dahl 卸载样本 7091 被拒绝。带 ALM/Dahl 线性项的增量势能为负，原相对容差误要求额外下降；改为 `delta_E <= 1e-5*abs(E_before)+1e-10` 后，同样本的连续两步通过。没有跳过样本或扩大迭代预算，旧尝试保存在 `reports/rod_history_v9/attempt1/`；`negative_merit_fix.json` 记录复现后的检查。

修正后首次完整训练完成 160 次更新、覆盖全部 36 条训练 episode，但验证均分由 1.062720 变为 1.064279；六个 rod 场景改善，旧双向附件回放退步，最优仍为第 0 次。发布检查因此拒绝生成新候选，完整结果保存在 `attempt2/`。下一轮保持网络、学习率、步长、训练步数和验证标准不变，只把官方场景四倍抽样改为等权 episode 抽样，使旧混合回放占比从约 16.7% 恢复到 44.4%。未通过修改验收分数或选取训练终态强制发布。

等权回放的 160 次更新也未解决退步，验证均分为 1.083256，记录在 `attempt3/`。因此将新增算子的首次校准改为阶段训练：从原 v8 权重开始，仅训练**已有的** rod 类型输入编码器，共 5760 个参数；总网络仍为 109332 参数，其余类型编码器、材料 FiLM、关系主干和两个响应 head 均冻结。没有新增 demo 专用网络或更换验证标准。六个新场景均已通过该编码器的非零反向梯度检查，冻结参数另作逐比特复核。此阶段不是所有共享参数的联合微调，其后仍需要带回放保护的联合训练研究。

`verification.json` 区分原始速度差与按 dt 归一化的单步增量差。不同批次大小存在 FP32 几何舍入，不能声称逐比特相同；同一批次中毒化另一条样本时，正常样本位姿和完整历史必须逐比特不变。六项的有限反向传播、32 步执行、完整状态重启和拒绝回滚均有独立记录。完整轨迹质量和物理实时性能仍以本轮训练后的 suite/native 报告为准。

校准阶段最终完成 320 次更新，验证按既定标准选择第 320 次；分数由 1.062720 降至 1.061480。冻结参数和训练源静态数组均已逐比特复核。旧四项能力由已训练父 checkpoint 保留，新六项均有真实优化抽样；总训练覆盖为 10/51，其余 41 项不能标为已训练。

首次完整推演另暴露留出刚度 1.1 的第 310 步拒绝：势能先以 FP32 计算几何再转 FP64，约 `3.6e-9` 的假上升掩盖了真实下降。GPU 保存状态重现该问题；将位姿、锚点、旋转与杆应变**在计算几何前**转为 FP64 后，原状态接受，连续后续 32 步通过。没有增大根阈值、增加候选或修改神经权重。失败轨迹和旧 checkpoint 留在 `prior_merit_precision/`，独立前后对照为 `merit_geometry_cuda_diagnostic.json`。新的候选运行检查保存在 `candidate_verification.json`，完整 suite 重新开始。

原生 Dahl 窗口已实际显示 4 根杆、材料/阻尼编辑和原版 frame 标记；`live_window.png`、`live_window.json` 保存执行证据。此短窗口是界面和真实推理检查，不能代替 14 秒完整任务。该次物理/墙钟比约 0.027×；每物理子步还绘制一次，因此 Viewer 的绘图 FPS 不是作者帧推进速度，更不是物理实时倍速。

随后发现单纯 FP64 势能仍会与固定源码的 FP32 力学装配在算术噪声处不一致。新的接受规则显式计算同一状态下逐能量通道的 FP32/FP64 几何差额，累加绝对值作为舍入区间，并记录使用次数和最大区间。主值角跨分支不计作舍入误差；根阈值和五档候选不变。原参数弯曲案例 4718/4800 步使用了该区间，最大约 `1.75e-6 J`，所以不能宣称严格势能单调下降。完整结果显示修正前后的整段位置误差近似相同，修正用于避免数值拒绝，没有消除模型误差。

`v9` 已完成六项的原参数及留出参数 episode 推演，均无 NaN 或中断，但 Michell 的实际屈曲任务失败：参考非平面 RMS 约 0.12–0.16 m，模型约 0.0006 m。`suite/summary.json` 因此记录 `QUALITY_FAILURE_RECORDED`；不将“步数跑完”写成验收通过。其余尚未执行的旧回放检查在已确定新失败后中止，不能计入本轮执行数量。

## 闭环粗空间及速度运输

Michell 暴露了旧粗空间的逻辑缺口：浮动闭环只有六个刚体模式，内部弯扭只能依赖固定四次局部更新，导致屈曲被压制。新 `shared_cycle_v10` 按资产闭环拓扑构造六个内部 Fourier 弯曲/扭转模式，不识别 demo 名，也不增加神经参数。

模式在每次内部更新中用**当前** rod Jacobian 的三个平移行重建：每条边一个 3×3 变换，闭合误差通过一个 3×3 系统消除，再用一次前缀和积分平移。这样模式不会因大变形重新引入高剪切刚度。内部模式与当前六个刚体模式在质量度量下分离，刚体模式使用解析单位增益，内部模式用共享网络的标量增益。闭环使用共同 trust 缩放，避免逐点截断破坏模式。辅助定位弦退化时切换到合法的姿态框架，不将辅助坐标退化误报为物理状态非法。

随后增加一次受势能和舍入区间保护的质量度量速度运输，再执行原固定四次受力更新。它只读取当前速度、位姿和物理参数；无教师查询和完整求解回退。边/闭合系统最多 3×3，动态粗块最多 6×6。新增算子成本必须计入推理时间，目前仍明显慢于物理实时。

`reports/rod_cycle_v10/mode_verification.json` 包含初始和已屈曲状态的独立几何差分、当前剪切像、质量正交及正定粗块检查，全部通过；参考几何剪切像最大约 `1.07e-15`。六场景 CUDA 重放、批次隔离、完整状态重启、拒绝回滚和反向检查也通过。曾捕获批量索引赋值的 PyTorch CUDA 广播错误，改为显式扩展尺寸后复核；没有放宽检查阈值。

使用相同父权重的算子原型在原 Michell 控制器下完整完成 360 帧/6 秒，原版 `test_final` 为 PASS；`michell_native_proto.json` 记录完整 VBD 和轨迹读取均为 0。原型 checkpoint 明确标为本阶段第 0 次更新，不能冒充新结构已经训练。之后的 `configs/shared_cycle_v10.json` 校准独立记录在新目录，仍只调整已有 rod 编码器。

自由闭环的长轨迹可能有不同屈曲相位。新阶段在训练开始前声明：保留世界坐标 pose loss，另以自由环协方差谱评价尺寸与非平面程度，并将 Michell 验证窗口延长至 2 秒。旧 v9 验证分数不能与该阶段直接比较；完整原版任务检查继续独立执行。不同帧的位置误差不能独自决定闭环任务成功。

`shared_cycle_v10` 已完成 160 次真实优化，验证选择第 160 次，分数为 `2.244585 → 1.783710`；训练源数组、冻结权重和共享梯度存储复核通过。总神经参数仍为 109332，此阶段只校准已有 rod 编码器的 5760 个参数。当前严格候选为 `checkpoints/shared_cycle_v10/shared_strict.pt`，SHA256 为 `a939ad81162f9fa8094568beff8166cbbd15e40d78f78266d5ac1d3cbd7bf64c`。训练后的原 Michell 360 帧/6 秒也通过原版终态检查，记录在 `reports/rod_cycle_v10/michell_native_trained.json`。

原生窗口入口现在默认加载这份单一候选：

```bash
cd /home/oem/code/worldparticle
./run-official-live.sh --demo vbd.example_cable_michell_threshold
./run-official-live.sh --demo vbd.example_cable_dahl_hysteresis \
  --material-scale 1.1 --damping-scale 0.8
```

两条命令都使用原版资产、控制器和渲染，窗口可编辑材料及阻尼后应用重置。六项纯 rod 场景本来没有接触，摩擦参数在此没有物理作用，入口会明确拒绝无效覆盖；需要摩擦和五类接地同屏时仍使用 `./run-coupled-live.sh`。两者的模型与能力边界在报告中分别记录，不能把后者的受限接地算子宣称为官方一般接触已接通。

当前物理/墙钟比只有约 0.02–0.04×，窗口展示的是实际在线生成过程，尚未达到 1× 物理实时。完整测试保留原时间步与全部子步，不靠减少物理子步提高帧速。逐项结果在 `reports/rod_cycle_v10/native/`，原版终态断言失败与数值中断分别记录；全部 51 项的最终验收仍未完成。

最新检查与复现命令：

```bash
.venv/bin/python scripts/verify_history_runtime.py
.venv/bin/python scripts/verify_history_native.py
.venv/bin/python scripts/run_mixed.py train --config configs/shared_cycle_v10.json
.venv/bin/python scripts/finalize_official_checkpoint.py \
  --config configs/shared_cycle_v10.json \
  --output-config configs/shared_cycle_candidate.json
.venv/bin/python scripts/update_official_coverage.py \
  --training-report reports/rod_cycle_v10/training.json
.venv/bin/python scripts/audit_training_coverage.py
```

重新训练或重新封装 checkpoint 后应重新执行运行与原生测试；检查报告按文件 SHA256 匹配，旧候选的终态结果不能自动转给新权重。

## 参考预算审计的新增发现

弯曲刚度案例原作者 20 次迭代的 8 秒参考端点位移约 0.211 m。相同资产、载荷和时间步，独立 CPU 参考改为 128 次后为 0.0669 m；新模型约 0.0558 m。CPU 的 20 次结果约 0.2114 m，与原 GPU 参考相符。证明作者预算在此例存在显著数值偏差，不能把全部差异都解释为材料或网络错误，也不能把 128 次结果冒充充分收敛认证。审计数据保存在 `reference_budget/`，没有混入训练 manifest。

独立前向积分在较晚真实输入上与固定源码对照通过，最大位置差 0、四元数差约 `5.96e-8`。较晚的局部力对照另有一项严格检查失败：Dahl 第 1199 步最大力/力矩差约 `2.86e-3`，原有 `3e-4` 绝对阈值未通过；失败及按固定源码进行主值角减法后的复查均保留。它不等于全模型任务失败，也不能写成完整物理算子精度认证通过，后续仍需分解高阻尼下的浮点几何误差。

进一步的独立分解已将该差异定位到应变求值：当前与上一步 angular strain 的差别约 `1e-8–4.5e-8`，`kd/h` 最大为 45000。仅在核验中以源码应变替换两侧输入、保留本模型 Jacobian 和装配，力差即降为 `3.81e-6` 并落入原阈值；不是 Jacobian/虚功装配的量级错误。此步骤只用于定位算术来源，源码应变从未进入模型推理或训练。原完整对照依旧为 FAIL，结构化分解保存在 `reports/rod_cycle_v10/late_force_diagnostic.json`，可重跑：

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/verify_rod_rows.py \
  --source-root .local/official_substeps_v1 --indices 1199 \
  --report reports/rod_cycle_v10/late_force_diagnostic.json
```

该命令会按原严格阈值以非零状态退出，并保存失败及分解；不通过放宽阈值将其改成 PASS。

## 完整任务结果及边界运输原型

v10 同一份已训练权重已完成六项原始控制器的完整任务，推理无完整 VBD、无轨迹读取、无数值中断。严格断言通过与否如下，不能只统计完成步数：

| 原版任务 | 时长 | 原版终态检查 |
| --- | --- | --- |
| bend stiffness | 8 s | PASS |
| bend/twist analytic | 6.5 s | FAIL：弯曲角 RMS 最大约 2.92°，阈值 0.02° |
| Dahl hysteresis | 14 s | FAIL：弹性挠度约 0.0194 m，低于原门槛 0.03 m；参考预算问题另见下文 |
| Michell threshold | 6 s | PASS |
| torsion material mapping | 8.5 s | FAIL：扭转分布 RMS 13.78° |
| twist transfer | 6.5 s | FAIL：V 形弯折前扭转约 0.47°，未达到 8° |

旧耦合 v4 的 240 步输出与保存基线逐比特相同，四个位姿/速度字段差均为 0；没有把旧耦合默认入口换成退步的权重。v10 的材料 1.1 留出 Michell 另外完成 2 秒推演，真实屈曲恢复，但世界坐标位置误差仍约 26%–29% L；形状谱、中心化形状图与原始误差同时保存，不能用形状指标掩盖原始误差。汇总为 `reports/rod_cycle_v10/summary.json`。

长任务揭示双端固定的旧 `s(1-s)` 单扭转模式不能及时把端点变化传入内部。v11 原型保留 v10 **全部神经张量逐比特不变**，依次比较以下物理空间变化：

1. 对自由 DOF 限制后的线性边界场，完整材料映射误差降到约 0.435°。
2. 使用每个刚体当前局部材料切线的三个扭转场：两端线性场及中点帽函数。扭转 3×3 块与余下五个梁场在当前 SPD 度量下分离，完整误差进一步降到约 0.104°。
3. 在固定四次受力更新前，对已有速度作一次质量度量的受保护运输；相同势能/舍入区间决定是否使用，不读取未来状态。材料映射完整 8.5 秒通过原版全部断言，RMS 约 **0.00498°**。

这些变化没有增加神经参数，没有按 demo 切换权重。梁块最大 5×5、扭转块 3×3；闭环仍保持原有最多 6×6 的独立块。固定 DOF、当前度量正交、独立几何差分、六场景 CUDA 重放/重启/批次隔离、拒绝回滚和有限反向均通过。独立匀速扭转探针中，单步角度误差从物理增量的约 0.56% 降到 0.038%。它不等于完整端到端精确梯度或全场景收敛证明。

速度运输原型还完整运行了弯曲杆传播与 Dahl。曲杆依旧未过严格检查：V 形弯折前约 6.52°，半圆后半段最大约 5.60°，均未达到相应的 8° 门槛。独立的原源码 128 次迭代完整任务可以通过，故该问题仍需修正弯曲与扭转的耦合空间，不能归咎于教师或改门槛。

当前原型为 `checkpoints/shared_boundary_v11/material_velocity_probe.pt`，SHA256 `20bfcfc669f301a36244e184f4d55a862ee45593969663929b23d08946ae9e12`。其网络来自已训练 v10，本算子阶段优化更新为 **0**，不能冒充又训练了一轮；实际训练覆盖仍为 10/51。原型的完整测试仅覆盖上述三个开放杆任务，其他场景有短运行检查，不虚报 v11 六项长时验收。真实窗口已开过并保存截图，执行与比较汇总在 `reports/rod_boundary_v11/summary.json`。

```bash
./run-official-live.sh --demo vbd.example_cable_torsion_material_mapping \
  --checkpoint checkpoints/shared_boundary_v11/material_velocity_probe.pt

CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/probe_rod_boundary.py
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/verify_material_twist_modes.py
.venv/bin/python scripts/verify_history_runtime.py \
  --config configs/shared_material_velocity_probe.json \
  --checkpoint checkpoints/shared_boundary_v11/material_velocity_probe.pt \
  --report reports/rod_boundary_v11/velocity_runtime.json
```

三个 `*_probe.json` 配置记录算子实验，不是新增优化结果。需要复现实验时，`scripts/prepare_rod_operator_probe.py` 可从已训练父权重创建新的不可覆盖原型，并明确记录零新增优化步；不要覆盖用于已有报告的 checkpoint。新生成文件的哈希须用于新的独立检查。

## 教师预算必须与材料参数分开

Dahl 的独立 CPU 审计保留同一 h、载荷及控制。按原版相同的胶囊起点测点，前三秒的弹性挠度峰值分别为：10 次约 0.1364 m、128 次约 0.02276 m、512 次约 0.02018 m、1024 次约 0.02016 m。512/1024 的控制/外力逐比特相同；整段最大位置差约 `3.64e-5 m`、最大姿态差约 `3.84e-5 rad`。默认 10 次 CPU/GPU 的最大位置差约 `4.96e-5 m`，不足以解释数倍的挠度差。此前较粗的比较曾使用 body origin；正式模型比较已统一为原版 `node_xyz` 测点，不能混用两者。

新模型前三秒的弹性及 Dahl 挠度峰值相对 1024 次参考约低 8.6%/8.5%。完整 14 秒 512 次参考另外记录在 `.local/rod_boundary_v11/dahl_cpu512_full.npz`；与最新算子推演对照，弯曲曲线 RMSE/参考峰值约 5.03%/6.36%，Dahl 扭转反力约 0.243%。反力按原版 joint range 平均，包含 FREE 根行的零项且未含黏性力矩；不能只平均 rod 行。弹性反力在该均值诊断下由端点运动几乎直接决定，不能单独作为内部传播精度证据。加载、卸载、残余应力及回线均有实际曲线，图与指标在 `reports/rod_boundary_v11/dahl_full_comparison/`。这比把默认 10 次轨迹全部当成材料真值更有解释力，但 **512/1024 的完整 14 秒收敛对照尚未完成**，不能把三秒对照扩写到整个周期。

原版挠度至少 0.03 m 的断言连高预算参考也不满足，因此保留严格 FAIL，并单独报告其对数值预算的依赖。当前十场景训练明确属于作者预算的诊断阶段；根据目标文档的 P1 要求，下一轮扩训需先替换和认证教师，不继续扩大已知欠收敛标签。全量 trace 完整性、真实优化次数、充分收敛教师和最终推理验收在进度表中分别记录。

v11 的这些增益来自几何/物理空间修正，不能归因于新增学习更新；下一轮仍须使用合格教师联合训练，并做相同预算关闭学习分支的消融。单位/分辨率和跨资产的独立分量尺度、一般接触、自接触与所有 51 项的最终验收仍未认证。

```bash
.venv/bin/python scripts/audit_dahl_reference_budget.py
.venv/bin/python scripts/plot_dahl_reference_comparison.py
.venv/bin/python scripts/summarize_rod_probe.py
```

## 2026-10-31：开放曲杆的当前兼容模式与完整参考

本轮继续修正曲杆传播，未改变全部 51 项的目标。新增算子仍使用同一份已训练 v10 的全部神经张量，不按 demo 选择权重。`rod_chain.py` 只由资产拓扑、固定端和参考几何生成空间：每条边用当前 Jacobian 的 3×3 系统重建平移；双端固定的闭合映射也是 3×3，用前缀和积分。曾尝试的特征分解无法进行 CUDA capture，失败保存在 `rod_chain_v12/eigh_attempt/`，改为正则化小系统后重新验证。

v12 使半圆后半段传播通过，但 V 形杆仍约 7.15°。v13 用累计转角添加参考曲率支持的材料旋转场，半圆传播接近高预算参考，V 形仍约 7.18°。这些变化均未放宽原版 8° 门槛。

高阻尼曲杆还暴露局部算术问题：`kd/h` 最大为 3e6，约 1e-7 的应变舍入差即可造成显著力矩差。原 FP32 源码力对照在第 0 步严格失败，最大约 1.91；匹配材料轴及逆旋转的多项式顺序后降至约 0.18，仍未通过。独立诊断中只替换源码应变、保留本模型 Jacobian，差异小于 4e-7，支持问题来自应变算术而非虚功装配；源码应变从未进入实际模型。

v14 在减法前用 FP64 计算历史与当前几何、阻尼增量、物理行和小块度量；状态、网络输入和持久历史继续使用原 dtype，避免 CUDA 重放截断状态。有限差分、微小增量、正定块以及六场景运行/反向检查通过。它没有明显改善 V 形杆；同预算关闭学习后仍失败。因此不能把剩余误差全部归因于浮点或通过重新训练掩盖空间不足。`--disable-learning` 现在可独立复现此消融；报告记录学习开关和实际激活参数数目，原版 VBD 仍被禁止。

v15 增加两个**材料法向弯曲方向**，支持由累计转角与弧长之差确定。直杆与均匀曲率资产不添加这些方向；集中曲率资产可以在局部弯曲和材料扭转之间交换响应。它们仍按当前剪切行重建、与扭转块作当前度量分离，最大动力学块保持 6×6，固定四次展开和五档候选不变。曾将弯曲方向对包含轴向拉伸的整个梁块分离，反而引入剪切；该几何失败保留在 `initial_geometry_failure.json`，修正后 70 个分量状态检查通过，最大缩放剪切像约 4.56e-8。

同一 v15 原型完整执行原版曲杆任务 390 帧/3900 子步/6.5 秒，**原版全部终态断言 PASS**：V 形弯折前约 **8.870°**，后半段最大约 **2.375°**；半圆后半段最大约 **17.280°**。完整 VBD 调用和轨迹读取均为 0。物理/墙钟约 0.0195×，尚未达到物理实时。原型为 `checkpoints/shared_flexure_v15/architecture_probe.pt`，SHA256 `3420723dca5935a66d514596f03d72e5d1b71099e85b171409c88d3df2887d87`；本算子阶段优化步仍为 **0**。

同时完成曲杆四份完整材料 episode（1.0、1.25 train；0.8 validation；1.1 test）的 128/256 次 CPU 参考，共八条轨迹。每份保持原 6.5 秒、h、控制器、真实参数刷新和物理输入，两预算的原版断言均 PASS；所有最大位置差/L 小于 4e-5、最大姿态差小于 3.1e-4 rad。另有原参数 256/1024 对照，最大位置差约 4.87e-5 m。配置和脚本分别为 `configs/refined_transfer_data_v14.json`、`scripts/prepare_refined_transfer_data.py`，逐文件 SHA 与收敛量位于 `reports/refined_transfer_v14/`。记录/收敛检查本身不会自动授权训练；后续训练 manifest 单独登记其初版范围。

Dahl 512/1024 的完整 14 秒对照也已完成：相同当前输入和物理参数，最大位置差约 **0.115 mm**，最大姿态差约 **1.05e-4 rad**。独立 FP64 小角度悬臂模型与 512 次参考仍有约 5.02% 的挠度 RMSE/峰值差异，不能只凭两预算接近宣称全部物理误差消失。线性化本身也不是完整非线性真值。该问题与此前原版 0.03 m 断言失败继续分别保留，新训练不加入这些已知欠收敛的默认预算标签。

扩展局部核验时另发现独立 FP64 旋转恒等式使用了直接转成 Double 的 FP32 四元数，未精确落在单位球面；提交前基线也复现该失败。现在只在独立 FP64 恒等式检查中重新归一化；与原 FP32 源码的力对照仍使用未修改的原始位姿，阈值不变。早期 stiffness/Dahl 源码力检查通过，曲杆原严格差异继续保留，不通过修改恒等式测试消除它。

```bash
./run-official-live.sh --demo vbd.example_cable_twist_transfer \
  --checkpoint checkpoints/shared_flexure_v15/architecture_probe.pt

CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/verify_chain_modes.py \
  --curvature --flexure --precision \
  --report reports/rod_flexure_v15/mode_verification.json
.venv/bin/python scripts/prepare_refined_transfer_data.py --generate
.venv/bin/python scripts/verify_legacy_replay.py
```

原型、新训练、参考收敛与最终 51 项验收在汇总中分别计数。实际训练覆盖仍为 10/51；一般接触、驱动/限位、自接触、多求解器接口和其余 41 项尚未完成。默认官方窗口仍为 v10，耦合窗口仍为已验证的 v4；不会因单项原型通过而自动替换默认模型。

## 完整参考的首轮校准与下一类算子

`shared_refined_v16` 使用 v15 的物理空间，从同一份已训练 v10 神经张量初始化。新数据为两条完整 256 次曲杆参考，加上 16 条旧耦合/独立接地训练 episode；另有 3 validation、3 test，保持完整参数场景隔离。没有加入旧作者预算的 Dahl、弯曲刚度等新标签，也没有把原始 trace 全部当成收敛教师。该次资格登记限于初版同 h 轨迹训练，不表示全部 P1 物理/时间离散认证。

已完成 **64 次实际优化**（约 248 s），所有 18 条训练 episode 均被抽样；验证选择第 **32** 次。新验证标准在训练前固定，均分 `2.9775701836 → 2.9775687481`，改善极小，不能将主要结构收益归因于这轮训练。只有已有 rod 输入编码器的 5760 个参数可训练，总网络仍为 109332；冻结张量逐比特保留，训练源静态数组和三种图布局的共享梯度存储检查通过。验证对曲杆的自主推进为前 1 秒，12 个单步样本遍布完整验证 episode；原版完整任务另行检查。

严格候选为 `checkpoints/shared_refined_v16/shared_strict.pt`，SHA256 `332f82906fe393b0189e9f30f127bdfd600e3c3bcba08988be1578c476ceced9`。训练后已重新通过六场景 CUDA/反向/隔离/重启检查，以及完整曲杆 6.5 秒和材料映射 8.5 秒的原版断言。更多完整任务的实际结果保存在 `reports/shared_refined_v16/native/`；没有把未执行的新版本任务继承为 PASS。学习分支在新空间中的净收益仍需同预算消融，不能仅凭打开网络且通过原版任务证明。

在完整任务运行期间，新增 `rigid_contact_rows.py` 作为其余 demo 的刚体接触基础。它区分 compliant ALM、legacy hard 和 legacy soft，包含接近阻尼、Coulomb 投影及平滑滑动、旋转表面锚点的摩擦力矩、数值乘子更新、相对接触点 Jacobian 与稀疏双体度量。法向阻尼使用几何骨架点，摩擦使用带偏移的表面点；接触的数值 rho 采用其 Delassus 支持策略，不误用 rod 的 9K 下限。

独立 CPU 核验覆盖三类各 240 行，共 **720 个局部接触**，直接对照固定 Newton 局部内核的力、力矩和 6×6 自块；数值乘子、接触 rho 策略、Coulomb 界、跨体度量正定性和同批次毒化隔离也通过。阈值未在失败后放宽：先修正随机探针的切向 C0 契约，再保持源码几何差分的求值顺序，避免阻尼放大减法舍入。初始严格失败保留在 `reports/rigid_contact_rows_v1/initial_probe_failure.json`。全局力矩只在有效表面锚点重合的合法构型上验证；不将任意冻结几何的罚力矩写成严格角动量守恒。

该模块尚未接入碰撞候选生成、接触 ID/代际历史、缓冲溢出、连续运动可行性和完整学习步进，**新增 demo 训练计数为 0**。下一类接入以原版 `vbd.example_vbd_rigid_rigid_contact` 为起点；只有完整链路和教师通过后才纳入实际训练。当前官方训练覆盖仍为 10/51。

```bash
.venv/bin/python scripts/prepare_refined_rod_training.py
.venv/bin/python scripts/run_mixed.py train --config configs/shared_refined_v16.json
.venv/bin/python scripts/finalize_official_checkpoint.py \
  --config configs/shared_refined_v16.json \
  --output-config configs/shared_refined_candidate.json
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/verify_rigid_contact_rows.py
```

已完成训练的目录和文件用于复核，不要覆盖。准备脚本会拒绝覆盖已有优化记录；复现实验应选新目录/配置。原生窗口仍可显式选择候选，完整任务结果与原型对照见 `reports/rod_flexure_v15/summary.json` 和 `twist_profiles.png`。

这轮还暴露一个后续结构限制：当前学习 coarse gain 只能改变既有空间的响应倍率，不能产生该空间以外的大尺度方向。固定四次局部传播难以弥补缺失的长程模式，因此继续扩大数据或只调输入编码器不能替代空间表达能力。v15 的曲率弯曲方向是通用资产几何规则，仍不能据此证明共享网络已经学会跨拓扑构造耦合模式。后续需要验证由共享特征生成有界数量的空间方向，再通过当前物理 Jacobian、固定 DOF 和小块正度量约束它们；同预算关闭学习、留出几何与分辨率将用于判断其实际收益。这是下一项研究方向，尚未实现，也不计作当前网络能力。

## 本轮完整复核与消融结论

v16 同一份第 32 次权重完成四项原版完整任务，均无数值中断、完整 VBD 调用或轨迹查询：曲杆传播、材料映射和 Michell 屈曲 PASS；解析弯曲 FAIL，三个 RMS 约 0.00639–0.00650 rad（最大约 0.372°），仍高于 0.02°。128/256 次原源码完整解析参考均 PASS，最大位置差约 4.28e-6 m、姿态差约 1.11e-5 rad；该项剩余误差不能归咎于原版断言或参考预算，需继续修正模型近似。

新空间的同预算关闭学习消融完整完成 6.5 秒，也通过原版曲杆断言。对 256 次参考的终态材料旋转 profile RMS（直杆、V 形、半圆）分别为：学习模型约 **0.00181° / 0.02199° / 2.68877°**；关闭学习约 **0.00166° / 0.01719° / 1.12012°**。这些测量没有证明该网络在新曲杆空间中带来净收益，半圆甚至有明显退步；不能把结构修正成功包装为神经网络效果提升。它是终态分布消融，不代替完整轨迹或公平速度比较。

1.1 倍材料的独立留出轨迹另完成完整 3900 子步/6.5 秒。直杆、V 形、半圆的位置 RMSE/L 约 **0.00145% / 0.01089% / 0.78851%**，姿态 RMSE 分别约 **0.00564° / 0.05834° / 5.73183°**；半圆仍有可见误差。未来标签毒化差为 0，固定点误差为 0，Dahl 记忆在此场景本来未启用。完整指标和数值 dual 误差均保存在 `heldout_transfer/evaluation.json`，没有只展示位置或终态成功。

真实原生窗口已再次开窗运行 60 帧/600 子步，并保存 `reports/shared_refined_v16/live_window.png` 与执行报告。窗口显示当前推理、材料/阻尼编辑后重置；绘图 FPS 与物理推进倍速分别记录。物理推进约 0.02×，尚未达到 1× 物理实时。默认入口保留此前权重，测试本轮候选请显式指定：

```bash
cd /home/oem/code/worldparticle
./run-official-live.sh --demo vbd.example_cable_twist_transfer \
  --checkpoint checkpoints/shared_refined_v16/shared_strict.pt
```

下一项完整 demo 接入仍是刚体接触，同时必须解决学习分支对已解析空间的干扰并验证其净收益。训练覆盖仍为 10/51；局部接触模块和本轮重复校准都没有增加独立 demo 数量。

## v19当前结构覆盖，优先于上文历史计数

共享向量模型已完成128次优化、选择64次，18个训练episode全部有实际抽样：16个五类混合场景、2个同一官方曲杆demo的完整材料episode。当前活跃网络的官方训练覆盖为**1/51**；旧结构10/51是历史实验，不继承到新网络。全51项原始子步trace仍只是数据准备，不是全部合格教师或全部已训练。

同一权重完整曲杆传播、材料映射、Michell原版终态断言均PASS。该三项结果只登记为`ORIGINAL_TERMINAL_PASS_ONLY`，不等于完整视觉/精度/性能验收；另外两项未因此计入已训练。一般物体接触与自接触尚未集成，接触局部核验和Michell八状态参考细化没有增加训练demo数。

当前证据为`reports/shared_vector_v19/training_coverage.json`和`summary.json`，模型结构、正负对照及下一步限制见[architecture_v4_directional.md](architecture_v4_directional.md)。混合窗口可运行`./run-vector-live.sh`，约0.1104×物理实时；默认旧模型不变。
