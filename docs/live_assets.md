# 资产、物理参数与窗口入口

最新648原生资产入口为`./run-native-asset.sh`，支持静态JSON、OBJ布料、
四面体软体、原生rod及刚体关节，实际开窗证据见v249/v250。格式、物理参数、
运行命令及准确范围统一见[native_asset_inputs.md](native_asset_inputs.md)。
当前CPU预览不具备实时性能，新的资产质量与主训练覆盖分别记录。

2026-10-30：用户要求以“输入资产＋物理参数→原生窗口推理”为后续交付形式。新的五类混合模型已经接管原生窗口，结构与实际契约见 [mixed_response_v1.md](mixed_response_v1.md)；模型仍在研究验证阶段。

## 当前可运行项

2026-11-01：cable 静止形状恢复任务已完成两个共享权重版本的完整 6 秒推理，官方检查与任务级形状检查均通过。最新已训练版本为 v41/25 项，使用显式的应力塑形材料方向；没有读取教师轨迹或调用完整 VBD。开窗入口：

```bash
cd /home/oem/code/worldparticle
./run-rod-contact-live.sh
./run-rod-contact-live.sh --stiffness-scale 0.5 --damping-scale 1.5 --friction 0.65
```

默认场景是 `cable.example_cable_initial_rest_pose`，保留原资产与控制。窗口展示实际逐步推理；当前速度明显慢于物理实时。参数改变功能有独立验证，但上述任意组合不等于已通过完整任务。Y 形分支的完整任务仍在测试，尚不沿用这个通过结论。新的完整对比在 `reports/force_material_ports_v42/trained25_force_visual.png`；旧常方向失败结果独立保留。

最新v20统一层次主干候选入口如下，混合资产及官方demo共用同一份冻结权重：

```bash
cd /home/oem/code/worldparticle
./run-hierarchy-live.sh
./run-hierarchy-live.sh --friction 0.65
./run-hierarchy-official.sh --demo softbody.example_softbody_hanging
./run-hierarchy-official.sh --demo vbd.example_cloth_stiff_material_hanging --material-scale 1.25
```

混合入口已实际开窗完成240帧，截图和报告在 `reports/shared_hierarchy_v20/mixed_live.*`；推理p50约81.66 ms/步，约0.0931×物理实时。它加载 `checkpoints/shared_hierarchy_v20/shared_strict.pt` 的第64次权重，四类DOF tokenizer、材料FiLM、层次注意力和向量旁路都在同一模型内。新结构实际训练覆盖5/51个官方demo，旧默认未晋升；一般关节ALM、动态物体接触/自接触和外部交换仍需接入。设计、训练取舍和完整任务证据见 [architecture_v5_unified.md](architecture_v5_unified.md)。

2026-10-31 新增v19研究候选入口，五类混合资产、双向附件及材料/摩擦编辑沿用原界面：

```bash
cd /home/oem/code/worldparticle
./run-vector-live.sh
./run-vector-live.sh --friction 0.65
```

该入口显式选择`checkpoints/shared_vector_v19/shared_strict.pt`（第64次权重），不更改旧默认。已实际开窗执行240帧，截图与报告在`reports/shared_vector_v19/mixed_live.*`；约0.1104×物理实时、71.73 ms/步。同一模型通过三个完整原版杆任务，但开发参数布料仍有退步，一般物体间碰撞/自接触尚未接通。设计和三方对照见[共享向量模型](architecture_v4_directional.md)。

此前混合模型入口仍可运行：

```bash
cd /home/oem/code/worldparticle
./run-mixed-live.sh
./run-mixed-live.sh --friction 0
./run-mixed-live.sh --friction 0.65 --set objects.2.material.mu=16800 --set objects.2.material.lmbd=25200
```

后续粗响应候选为 `./run-mixed-coarse-live.sh`，同一资产及交互方式，独立 checkpoint；[结构对照](mixed_coarse_v2.md) 记录相对 v1 的改善、负结果和成本。旧入口继续保留为对照。

当前双向附件入口为 `./run-coupled-live.sh`，见[附件与条件化模型](coupling_v3.md)。同一份权重可用 `--asset assets/live/mixed_response.json` 运行原独立资产，或将两个 `attachments.*.stiffness` 设为零断开连接。参数面板增加附件刚度；动态物体碰撞仍未启用。

资产 `assets/live/mixed_response.json` 同屏包含关节、真正的自由刚体、软体、布和 cable。界面展开各 material 可改弹性/质量，Friction mu 改统一摩擦，点击 Apply parameters + reset 应用。同一 checkpoint 在线推理，当前仅各物体与静态地面接触，未加入物体间接触/自接触。默认循环 2 秒实验段。实测约 25 FPS、0.206× 物理实时，尚未达到 1× 物理实时性能。

先前默认 ALM 混合参考的资产是 `assets/live/mixed_ground.json`，离线 VBD 命令如下；它与新模型的有限弹性契约不同，不能混为精度对照：

```bash
cd /home/oem/code/worldparticle
.venv/bin/python scripts/run_mixed_reference.py --window
```

这是**离线 VBD 参考窗口**，标题明确标记 REFERENCE ONLY。完成 240 个物理步后关闭，不把参考冒充学习推理。64/128 参考与独立检查保存于 `reports/mixed_v2/`。可用 `--friction 0` 同时改变粒子、body 和地面的系数；输出包含完整输入快照。

旧结构的窗口基础设施另可测试：

```bash
./run-live.sh --asset assets/live/cloth_slide.json --friction 0.4
./run-live.sh --asset assets/live/softbody.json --set material.mu=10000 --set material.lmbd=15000
```

界面提供 Pause/Step/Reset，修改材料后点 Apply parameters + reset；使用 Newton 原生 ViewerGL，鼠标施力进入模型的外力/力矩 predictor。默认重复 checkpoint 的 2 秒实验段，可取消循环以检查更长推进。`--frames N --screenshot PATH --report PATH` 用于自动窗口检查，正常运行不限制窗口帧数。

**旧 `live_v2` 模型未通过长 rollout 的效果验收**：2 秒留出场景 RMSE/L 为软体 16.5%、布 55.8%、关节 32.0%、rod 13.0%、滑动布 55.5%；滑动布运动量明显错误。窗口和执行检查通过只说明输入/渲染/推理路径可用。旧权重保留为新结构的对照，不继续用增加训练数据掩盖结构问题。

## 参数语义

| 参数 | 当前含义 |
| --- | --- |
| 软体 mu/lmbd | 锁定 Newton 体材料的 Lamé 参数，Pa；显式 E/ν 输入只用于此 3D 本构 |
| young_modulus/poisson_ratio | 使用 μ=E/[2(1+ν)]、λ=Eν/[(1+ν)(1−2ν)]；不同时传 mu/lmbd，本轮 ν∈[0,0.5) |
| 布 mu/lmbd、bending | Newton 膜模型和离散弯曲参数；不冒充未定义厚度换算的 3D E |
| rod stretch/shear/bending/twist | 固定 API 的四类刚度；截面与参考长度另存，不能把它们直接等同于 E |
| density / mass | 体密度或节点/物体质量，按资产家族定义；OBJ 布也可用 areal_density |
| plane particle_mu/ground_mu | 粒子—地面采用双方几何平均 sqrt(mu_a*mu_b)；`--friction` 同时设置两端。此前算术平均说明已纠正；旧训练均取两侧相等，不改变原标签 |
| plane ke/kd | 法向接触罚刚度与阻尼；不是物体弹性。材料 damping 当前仅支持零值 |
| activation_radius | 数值接触激活偏置；当前粒子物理面为节点所在表面，与候选 gap 分开 |

静态 OBJ 布、tet_npz 软体、参数网格、rod 点列和简单机构由 `assets.py` 构造。窗口只使用静态模型构造和渲染，完整 SolverVBD 的构造与 step 被禁止；不读教师轨迹。body 位置以世界质心为模型状态，渲染时转换回 body origin。

旧窗口的平面接触只实现粒子接地；新混合模型已接通 body/rod 的 BOX/CAPSULE 平面接触与旋转前缀检查。不同资产族、一般网格接触和自接触需要后续适配与验证。

## 确定性与运行证据

受保护共享网络的研究窗口已接入同一资产/参数界面。显式运行 v18 候选：

```bash
./run-coupled-live.sh --checkpoint checkpoints/shared_inverse_v18/shared_strict.pt
```

该候选已执行五类混合场景240帧，截图及证据在 `reports/shared_inverse_v18/mixed_live.*`；实际约0.108×物理实时。它仍有部分布料回归，不能视为已替换旧默认模型或完成全部51项。设计和同预算消融见 [architecture_v3_protected.md](architecture_v3_protected.md)。界面中的弹性、质量、接触摩擦等仍由资产及物理残差决定，学习分支不把教师迭代数作为材料参数。

窗口启用 PyTorch 确定性运算及固定 CUBLAS 工作区；merge 采用排序/前缀和，避免浮点 atomic 聚合以及动态形状的确定性 scatter 与 CUDA capture 冲突。没有引入稠密 N×N merge trace。默认 CUDA graph 重放同一学习步，`--eager` 可对照。

新模型运行检查为 `scripts/verify_mixed_runtime.py`：固定位置与姿态、eager/CUDA 重放、快照、重排和批次隔离；另有 `scripts/verify_mixed_capsule.py` 对照旋转 capsule 的局部力/力矩/完整块。新报告在 `reports/mixed_response_v1/`。

旧 `scripts/verify_live_runtime.py` 比较粒子平面法向/摩擦力、零摩擦切向力、平面限步和重放。初次混用量纲的阈值失败和 PyTorch 确定性索引/capture 问题均保留在 `reports/live_v2/initial_failure/`。这些是旧运行层检查，不是新结构或长期精度验收。

首次扩展教师到 2 秒时发现低刚度软体反转，最低 detF 约 −0.24，训练停止并保存失败；把该悬挂资产的刚度范围提高 10 倍后重新生成，新数据生成器检查整条轨迹的 tet 合法性，不裁剪标签。无接触旧四类的回归报告另存 `reports/live_v2/regression_v1/`，未覆盖用户重跑后的 `reports/pilot_v1/`。
