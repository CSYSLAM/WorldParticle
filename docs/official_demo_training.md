# 官方 VBD demo 接入与共享训练

这是 v4.1 目标下的增量研究记录。目标仍是全部相关 VBD demo、共享权重、材料参数控制、物体耦合和自接触；本阶段不宣称全部完成。原 WorldParticle 没有这里新增的跨类型共享动力学能力。

本文记录 v8 的四场景阶段。后续已扩展到同一权重的 10 个场景，原生入口默认加载 `shared_cycle_v10`；最新结果与剩余 41 项见 [all_demo_training.md](all_demo_training.md)。下文显式指定 v8 的命令用于复现该阶段。

## 覆盖范围和数据

Newton 固定为 `25298aea1691e060c86f95e8d2b773c898c006d3`，源码未修改。`reports/official_demos/coverage.json` 保留全部 51 个候选及其独立状态；51 个构建检查成功只代表原场景可以构造，不代表训练或验收成功。带多个求解器的 ADMM 示例明确选择其 `vbd-cable` 路径。

当前直接导入以下四个原版场景，没有缩小网格、修改物理步长、去掉原有固定边或关闭自接触：

| 场景 | 原始规模 | 物理步长 | 作者迭代数 | 已采样时长 |
| --- | --- | --- | --- | --- |
| `softbody.example_softbody_hanging` | 1300 点，3840 四面体，四种阻尼 | 1/600 s | 10 | 2 s |
| `vbd.example_cloth_stiff_material_hanging` | 2500 点，4802 面，膜刚度 1e8 | 1/600 s | 10 | 2 s |
| `vbd.example_cloth_stiff_material_stretch` | 2205 点，五种泊松比，210 个运动边界点 | 1/600 s | 20 | 6 s |
| `basic.example_basic_dzhanibekov` | 1 个自由刚体，真实质心与惯量 | 1/240 s | 4 | 8 s |

生成器调用原始 `Example.step()`，在每个物理子步记录状态。拉伸控制仍按原来的帧时钟运行，模型每步收到的外部边界命令只包含固定实体的位置和姿态；命令数组没有动态粒子的未来位置。实时入口直接执行原控制器，不读取这些轨迹文件。

四个场景分别生成两条训练、一条验证、一条测试参数轨迹，共 16 条。加上原有五类型和双向连接的 20 条回放轨迹，总计 36 条：24 条训练、6 条验证、6 条测试。训练时校验文件 SHA256；测试行在加载训练样本前跳过。测试轨迹已经用于研究诊断，因此不宣称严格封存盲测。

材料系数整体比例的训练值为 1.0、1.25；布料和刚体验证值为 0.8，测试值为 1.1。软体验证使用 1.15：原 0.8 参数的教师产生负体积，原始失败数据保存在 `softbody_validation_failed_factor0.8.npz`，未混入有效训练集。刚体比例作用于初始角速度；其余场景作用于材料系数。

这批监督首先复现作者默认求解预算。它不是 v4.1 所要求的充分收敛教师认证：高刚度布料的 64/128 次迭代对照，最大位置差约 2.63% L，整段 RMSE 约 0.209% L，未通过原计划的严格最大误差阈值。高预算轨迹单独保留。四个默认预算的参考轨迹均已实际通过原版 `test_final`，报告在 `reports/official_demos/teacher_final/`。

## 新物理和几何算子

材料阻尼按照所固定 Newton 的局部数学计算实现。四面体和膜使用 `C = F^T F` 的变化，系数分别为 `kd * rest_volume / h` 和 `kd * rest_area / h`；弯曲使用 `kd * rest_edge_length / h` 乘二面角变化。每次物理步的起点固定，K 次内部更新不会重置阻尼历史。与 Newton 独立内核对照的力及局部矩阵最大相对误差小于 1.9e-6，刚性旋转产生的阻尼为数值零。

粗尺度正定度量增加 `J_C` 形式，避免将刚性转动当作膜拉伸。它是预条件度量，不是完整非线性残差的精确 Jacobian；前向仍评价完整动力学残差。

每个四面体连通分量分别验证整个线性候选路径的行列式多项式，避免四个独立软体共用一个截断值。官方软体允许正体积下限 0.01；旧混合场景仍用 0.05。原版默认软体可压缩至约 0.0466，不能把它伪报成穿透或翻转，也不能不记录阈值变动。

独立布料的候选可分成集体运动与局部应变余量，再用有限旋转运输集体部分。整片刚性转动模式通过边长保持、零更新不漂移、分段反向差分和地面路径检查。附着于刚体的布料仍走原有联合保护路径；四面体仍走多项式保护路径。

进一步加入六个内禀弯曲模式。程序根据参考网格和平面固定边识别规则截面，而不是识别 demo 名字。截面转角用余弦基展开，积分各段的旋转位移；候选余量保留所有局部自由度，因此没有把布料替换成一条规定好的运动轨迹。粗系统最多 6×6，新增神经参数为零。双固定边拉伸场景不会误用这一路径。参考网格检查中，有限弯曲后的最大相对边长误差约 1.8e-13，膜应变切向为零。

弯曲路径的地面运动上界是各段 `length * abs(angle)` 的前缀和，再加局部余量的向下运动；它覆盖整个候选弧线。这里只覆盖已识别布料与平面的路径，不能据此声称通用物体碰撞或自接触无穿透。

小步长下每步从静止候选重新求解，会把有限 K 的误差反复施加到已有速度上。新增的集体速度初始化先把当前速度投影到弯曲模式，沿受保护弧线运输，再执行受力修正。它只使用当前状态，不添加教师状态或完整动力学求解；其独立长轨迹实验保存在 `reports/official_demos/transport/`。

## 训练和失败记录

所有类型继续使用同一套共享网络，109332 个参数。材料 FiLM、关系编码、共享注意力和正响应结构保留；不同场景的时间步从自己的元数据读取，并计入训练图签名。多个图使用独立静态载体，训练结束复核源静态数组指纹和共享梯度存储。

训练图缓存还区分关系类型、接触归约约定及参考几何，避免结构尺寸相同但物理规则不同的场景复用错误的图。独立检查覆盖上述差异，当前 24 个训练样本仍对应本次实际训练使用的 6 种图布局。

官方子步较小，监督位置误差按 `(h_ref / h)^4` 缩放，以比较加速度尺度。现有全局位置尺度还会受场景尺寸影响，所以评估同时给出米制误差、场景归一化误差和单个物体自身尺寸归一化误差，避免五片布料的间距掩盖每片的误差。

首轮在第 178 次更新触发梯度范数错误。独立复现确认每个梯度均有限，FP64 范数约 1.27e21，FP32 范数累积溢出；改为 FP64 计算范数后可正常裁剪，真正的 NaN/Inf 仍拒绝。

`controlled` 实验完成 480 次更新，验证选择第 80 次；后续更新未改善验证集。`bending` 实验完成 320 次，验证仍选择初始化点，不能把最后一次更新当作改进结果。全部负结果保留。

`transport` 实验从已训练的 `controlled` 第 80 次权重继续，共 160 次更新，验证选择第 160 次。24 个训练样本均实际抽样参与，记录在 `sampled_training_updates`；验证分数由 5.195 降到 4.963。这是两步监督和短验证片段的分数，不等于完整轨迹误差同比改善。默认候选是 `checkpoints/shared_official_transport_v8/shared_strict.pt`，SHA256 为 `cb3c4a4e05b22a91da8daf4ca8c044baac11962aa7593684c5d25832523a513e`。

高刚度展开的精确反向梯度很大。弯曲实验另有明确的近似反传策略：停止已装配物理残差的导数，保持几何和响应分支可导，以两步监督训练。四个原始状态检查中，完整和近似反向策略的前向输出完全一致，梯度有限。这不是端到端精确梯度；对应报告明确记录 `exact_end_to_end_gradient: false`。

## 完整推演结果

同一候选权重完成四个官方场景和两个旧混合场景，共 8400 个物理子步；四个官方场景的原版 `test_final` 均为 PASS。该检查主要验证范围、速度、能量、翻转或面积关系，不能替代精度验收。

| 官方场景 | 完整时长 | 位置 RMSE / 单个网格尺寸 | 其他结果 |
| --- | --- | --- | --- |
| 高刚度布料悬挂 | 2 s | 13.70% | 原版终态检查 PASS；形状仍有明显误差 |
| 四软体悬挂 | 2 s | 0.07%–10.75% | 最大阻尼那一组误差最大；体积始终为正 |
| 五泊松比布料拉伸 | 6 s | 0.08%–0.11% | 五片布料均通过原版面积检查 |
| 自由刚体翻转 | 8 s | 质心位置约 1.5e-12 m | 能量、翻转检查 PASS；姿态 RMSE 0.976 rad，仍有相位差 |

网格尺寸是该物体参考顶点的最大跨度；刚体组的位置仍使用声明的参考长度，不能把质心跨度当作形状尺寸。四场景均没有完整物理步冻结，没有教师回退。布料两秒误差随物理改动从约 24% 降至约 13%，但本次神经微调的验证分数改善没有保证整段误差同比改善。

新权重对旧连接案例存在回退：相同 `mixed_09` 数据上，刚体误差由 v4 的 4.06% L 升至 6.87% L，布料由 4.16% L 升至 7.27% L。因此旧窗口的默认权重仍为 v4。旧权重在当前代码下重新推演，`x/q/v/omega` 与归档预测的最大差均为零。

独立计时包含完整新求解器的物理、网络、几何和状态复制，排除加载、CUDA 图建立、控制器和渲染：高刚度布料约 103.5 ms/步，软体约 139.8 ms/步，拉伸布料约 99.2 ms/步，自由刚体约 5.46 ms/步；对应物理时间与墙钟时间之比约为 0.016×、0.012×、0.017×、0.763×。这不是 VBD 加速结果，尚未达到实时性能目标。

完整汇总在 `reports/official_demos/summary.json`；逐例推演在 `transport/suite/`，实际形状比较在 `transport/cloth_comparison.png`。相对于全部 51 个 demo 的目标，当前状态仍为 `RESEARCH_PROGRESS_PARTIAL`。

## 原生窗口

入口是 `run-official-live.sh`。它构造原始资产、物理参数、控制和渲染对象，只把步进换成共享模型。完整 `SolverVBD` 的构造和 `step` 不参与推理；没有读轨迹或教师回退。每个接受的物理子步都能渲染，而控制器仍保持作者原有时钟。窗口提供材料比例、λ 比例、阻尼比例、有效摩擦系数以及应用参数并重置。

已完成四个场景的原生接口冒烟检查，自由刚体已完成 8 秒原生推演并通过其原始 `test_final`。窗口截图是实际运行结果。完整尺寸场景仍远未达到 1× 物理实时速度；最终质量与性能以每个候选权重的独立评估为准。

```bash
cd /home/oem/code/worldparticle
./run-official-live.sh --demo vbd.example_cloth_stiff_material_stretch \
  --checkpoint checkpoints/shared_official_transport_v8/shared_strict.pt
```

可把 demo 改为上表中的其他三个名字。参数也可以从命令行指定，例如 `--material-scale 1.1 --friction 0.3`。

`--material-scale` 同时缩放原有材料系数，`--lambda-scale` 和 `--damping-scale` 再独立调整相应项。例如 `--material-scale 1.1 --lambda-scale 0.9 --damping-scale 0 --friction 0.3` 已完成原生窗口冒烟检查。希望先看较流畅的推理过程，可选择 `basic.example_basic_dzhanibekov`。

同一权重也可以继续使用原有资产 JSON 和物理参数窗口：

```bash
./run-coupled-live.sh --checkpoint checkpoints/shared_official_transport_v8/shared_strict.pt
```

环境记录在 `configs/official_environment.json`。原生入口使用项目 `.venv`；参考采样使用 Newton 自己的 `uv` 环境。高刚度布料读取原始 USD 资产，需要 `.venv` 中的 `usd-core==26.3`。

## 复现与剩余工作

```bash
.venv/bin/python scripts/audit_official_demos.py --probe
.venv/bin/python scripts/verify_material_damping.py
.venv/bin/python scripts/verify_collective_retraction.py
.venv/bin/python scripts/prepare_official_training.py --generate
.venv/bin/python scripts/prepare_controlled_training.py
.venv/bin/python scripts/verify_cloth_bending.py
.venv/bin/python scripts/verify_approximate_backward.py
.venv/bin/python scripts/verify_training_cache_contract.py
.venv/bin/python scripts/run_mixed.py train --config configs/shared_official_transport_v8.json
.venv/bin/python scripts/finalize_official_checkpoint.py
.venv/bin/python scripts/validate_official_suite.py
```

51 个候选已全部完成原版 10 帧执行和参考片段采样，原始片段在 `.local/official_reference_snippets/`。它们只用于执行审计：帧级数据不能替代物理子步、控制和 ALM/Dahl 历史，所以没有直接混进当前网络训练。自接触的确定性 CUDA 图会累积排序工作区，八个案例使用保留原始 `step` 和控制器的 eager 执行，具体模式逐例记录。

MuJoCo 耦合案例的原环境为 3.12，而所固定源码要求 `mujoco-warp~=3.16.0`。已将 MuJoCo 和 MuJoCo-Warp 3.16.0 放到 `.local/official_ref_overrides/`，只通过参考工作进程的 `PYTHONPATH` 启用，Newton 原环境和源码均保留。配置在 `configs/official_reference_overrides.json`；前两轮的显存及依赖失败记录保留在执行审计的 `attempt1/`、`attempt2/`。参考采样和学习推演回归串行执行。

尚未接入训练的 47 个候选全部留在覆盖清单中。接下来需要通用粒子 VF/EE 自接触与运动保护、动态物体接触、关节与刚体 ALM 辅助状态、驱动/限位、Dahl 材料历史，以及多求解器耦合视图与反力。它们没有被关闭后冒充原版 demo。当前四场景的收敛教师、高刚度布料长轨迹质量、完整窗口性能也仍须继续完善。
