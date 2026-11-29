# WorldParticle · Shared VBD Research

本分支保存跨类型共享动力学模型的研究实现。共享网络处理软体、布料、刚体、关节与 cable/rod；解析物理算子与网络协同推进。原 WorldParticle 实现仍在 `models/`、`trajectory_model.py` 等文件，说明见 [原始项目](docs/ORIGINAL_WORLDPARTICLE.md)。跨类型共享属于新增研究能力。

当前发布版为 **v24 / cloth fine-tune step40**。同一份权重完成六个机器人任务，名义每帧三子步，每物理步两轮解析预测和一次网络校正。共享特征 648 维、12 头注意力、6 层编码 / 4 层解码，活跃参数 46,884,109。详细结构见 [当前架构](docs/CURRENT_ARCHITECTURE.md)。

本地后续研究状态见 [v50 统一表面动力学修复](docs/surface_unified_recovery_v50.md)。抓布夹持与 W1 装袋已有改善，布料形变和原版扭布的同权重联合验收仍未完成，未替换发布权重。

## 模型与环境

[当前模型目录](model_releases/shared_vbd_v24_cloth40/README.md)包含精确配置、校验摘要和六个不超过 32 MiB 的权重分块；与本次源代码一起提交。完整权重 188,146,967 字节，SHA256 `1aac9909419fbb8dda7beef4f0d533050d4ce4191849ebd54ba37dd6a85a2132`。

```bash
git clone --single-branch --branch research/shared-vbd-v24-20261120 \
  https://github.com/CSYSLAM/WorldParticle.git
cd WorldParticle
# 在已准备好的 Python / Torch / Warp 环境中执行
python -m pip install -r requirements-vbd-assets.txt
python scripts/fetch_model_snapshot.py
python scripts/verify_model_snapshot.py
```

测试环境为 Python 3.12、Torch 2.7.1+cu128、Warp 1.17.0。使用独立 Newton checkout，修订固定为 `25298aea1691e060c86f95e8d2b773c898c006d3`；不要切换用户正在使用的其他 Newton 工作目录。

```bash
export WP_VBD_NEWTON_ROOT=/path/to/pinned/newton
```

未指定环境变量时，机器人统一入口使用 `.local/newton_pinned_25298`。W1 默认资产 `~/下载/assets/w1-030/robot.urdf`，Piper 默认资产 `~/下载/assets/scene/松灵 Piper 机械臂-urdf/piper/piper.urdf`；其他机器可通过 `--asset` 指定。机器人资产与训练数据不包含在源码发布中。

## 六个机器人 demo

```bash
# 选一个场景，完整 GPU 推理后渲染视频
python scripts/run_robot_validation.py --scene cloth --render
# 边推理边开窗（显示速度取决于推理速度）
python scripts/run_robot_validation.py --scene w1 --window
# 六例视频集中输出；目录须为新目录
python scripts/run_robot_demo_suite.py --output outputs/my_robot_suite
```

| `--scene` | 内容 | 名义子步/帧 | 已测整体 FPS |
|---|---|---:|---:|
| `franka` | 夹软块、抬起、保持 | 3 | 0.74 |
| `w1` | 左手持柔性袋，右手装块 | 3 | 0.46 |
| `cloth` | 从上方夹起自由布角 | 3 | 0.92 |
| `piper` | 抓软块放到自由刚体块上 | 3 | 0.74 |
| `w1_dual` | 无垫块侧夹刚体圆柱和软球 | 3 | 0.67 |
| `franka_rigid_cloth` | 抓刚体、搬运、松爪放到布上 | 3 | 0.70 |

六例均完成时间线和相应任务/保存帧检查，零拒绝重试。W1 装袋有少量接受步自适应细分，实际网络调用 877 次；其余严格每输出帧三次网络调用。计时包括网络、物理、碰撞、控制、同步和记录，排除离线视频渲染；不是单独神经前向吞吐，也不是隔离负载的性能基准。

[六例说明和复现](docs/robot_demo_suite.md) · [抓布微调与消融](docs/robot_cloth_finetuning.md) · [Piper](docs/piper_soft_place.md) · [发布验证记录](model_releases/shared_vbd_v24_cloth40/validation_summary.json)

最初两轮同权重执行优化保留了 `reference` 默认。策略 `--execution-policy fused_fast` 融合候选能量、运动及约束投影，并在物理调用内允许普通 GPU 并行聚合；它保留 FP64 物理精度与原来的检查，但不保证逐位复现。局部交错测试、完整回放及使用方法见 [第二轮推理优化](docs/inference_execution_v26.md)，第一轮结果见 [推理执行优化](docs/inference_execution_optimization.md)。完整任务与热运行短窗的计时范围不同，不能直接换算。

第三轮候选 `fused_device` 继续融合稀疏响应、小矩阵及运动检查，并复用版本化拓扑索引。三个受控短窗对上一版耗时降低约 16%～24%；六例首次完整回放五例通过任务检查，抓布的外观检查在完整重复中有波动，因此尚未提升为默认。完整推理仍约 1 FPS，设计、边界与结果见 [第三轮推理优化](docs/inference_execution_v27.md)。

可选 `fused_graph` 使用有界 CUDA Graph，原理与早期结果见 [有界 CUDA Graph 推理](docs/inference_execution_v29.md)。后续复核修正了旧 Franka 热运行脚本的控制器频率，因此旧 2.25 FPS 只适用于旧测试频率；正式完整录制不受影响。

最新一轮在图路径合并物理检查与拓扑元数据传输，省去未使用的关系槽位，并接入单步纯运动学缓存。现已默认采用 `auto`：CUDA 的 Franka 软块、单角抓布和 W1 装袋自动选择 `fused_graph`；CPU 和其余三个场景保留 `reference`，显式策略参数优先。同条件七样本短窗对前一版图配置耗时降低约 2.1% / 4.2% / 3.2%（Franka / 抓布 / W1）；Franka 保持段约 2.27 FPS，包含预热的完整计时约 1.19 FPS，仍未实时。实现、测时边界与完整任务结果见 [同步与运动学优化](docs/inference_execution_v30.md) 和 [结果目录](outputs/inference_speed_v30/README.md)。

后续优先评估将材料补偿、重复解析响应与部分近似逆交给共享网络学习；源码审计、GPU 调用计数及分阶段设计见 [可学习物理模块评估](docs/learned_physics_replacement_v31.md)。该审计之后，第一阶段材料补偿读出层已实现并训练；其他替代模块仍为研究设计，当前默认模型未切换。

材料补偿替代的第一阶段现已完成：共享主干冻结，新增读出层在三例完整 GPU 任务中替代最终材料求解，当前仍为 A2+N1、尚未更换默认权重。训练和验证边界见 [共享材料幅值实验](docs/shared_material_correction_v31.md)。

后续 A1+N1 实验已完成 64 次主干/材料读出联合微调，通过三例完整 GPU 任务；同状态交错测量帧率约提高 24%，尚未证明通用整段加速，默认模型保留。省略补偿对照、训练教师和验证范围见 [材料补偿与解析前缀实验](docs/shared_material_prefix_v32.md)。

同一 step64 权重随后完成六项固定 GPU 任务检查，推理快照和恢复命令见 [v32 A1+N1 模型](model_releases/shared_vbd_v32_a1/README.md)，六例入口为 `configs/robot_validation_v32.json`。新增场景包含 Piper、W1 双手和 Franka 刚体上布；Piper 局部体积压缩仍需复核，详情见 [六例扩展检查](docs/v32_six_scene_validation.md)。这不代表全部 42 个官方 demo 或统一材质质量验收通过。

[v33 大优化设计](docs/architecture_v33_gpu_direct_response.md)提出直接学习状态校正、删除网络阶段的重复矩阵/约化求解、GPU 常驻状态、受训练的大步长和可选条件专家。直接状态校正已进入本地实验；GPU 常驻状态与条件专家尚未作为默认路径启用，现有稳定模型不变。

## 研究边界

原生 VBD 仅用于离线教师和独立参考，模型推理不调用 VBD、Featherstone 或原生求解器回退。材料本构、接触、关节、解析预测、约束检查等物理计算仍然存在。当前不宣称纯单次前向替代整个求解器，也没有证明相对原生 VBD 的通用精度或速度优势。

本次布料微调来自 6 条完整训练轨迹、1 条独立材料开发轨迹及既有类型回放，40 次更新。固定开发窗口 loss 下降 15.4%；没有全量重验全部 42 个官方 VBD demo。发布检查点含权重、配置和训练摘要，不含优化器/RNG，不能直接宣称精确续训。

## 代码入口

- `src/wp_vbd/`：共享网络、解析材料/接触/关节算子、接受历史及 Newton 适配。
- `scripts/run_robot_validation.py`、`run_robot_demo_suite.py`：单场景和六例批量入口。
- `scripts/collect_vbd_augmentation.py`、`collect_robot_cloth_substeps.py`：离线 VBD 教师采集。
- `scripts/train_analytic_corrector.py`、`train_robot_cloth_corrector.py`：共享主干训练与定向微调。
- `scripts/verify_*.py`：有物理/梯度意义的契约检查；临时日志不入库。
- `configs/robot_validation_cloth_ft.json`：六例的权重摘要、动作和数值策略。

历史 step156 快照说明保留在 `model_releases/shared_vbd_step156/`，其权重可从原有冻结标签恢复。当前默认入口只使用 v24 新权重。

v33 直接响应实验完成一轮全数据课程但未通过完整效果检查，见 [失败诊断](docs/direct_response_v33.md)。原始实验权重保留在本地 `outputs/direct_v33/train_epoch1_complete/step_000150.pt`，未发布。后续修复及本地验证见 [v35 工作记录](docs/direct_response_v35.md)，不作为稳定默认模型。

材料读出单独微调未恢复完整抓布，结果见 [v37 工作记录](docs/direct_response_v37.md)。当前[位置与末速度分离的 v38 联合微调](docs/direct_response_v38.md)已完成六项机器人录像与复核，抓布形状恢复；Piper 仍有局部压缩退化，默认权重尚未切换。42 个纯 VBD demo 已参与训练及窗口检查，尚未全部完成整段效果验收。未经明确要求，不推送实验代码、分支或权重。

[v39 局部体积与时间一致性微调](docs/direct_response_v39.md)完成抓布、Piper、W1 三项完整 GPU 任务检查，Piper 单次最小单元体积比由约 0.011 提高到 0.214。[v40 表面时序读出](docs/direct_response_v40.md)也完成同三例 GPU 任务检查，本次抓布保持末段二阶差分较 v38 降低约 22%，展开形状保持；Piper 复核最小体积比约 0.067，暴露受压通路仍有运行间波动。整体开发损失未改善，保留为本地演示候选，不改变稳定默认入口。

用户仍认为抓布与 Piper 连续运动不自然。[v41 因果时序改造](docs/causal_dynamics_v41.md)吸收参考世界模型的历史读取、步长条件化与自身状态训练。[仅纯 VBD 的 100 epoch 日程](docs/pure_vbd_100epoch_v41.md)在 33 次更新后因训练过慢停止，未完成一个 epoch；[缓存监督与少量闭环校准](docs/cached_dynamics_training_design.md)已经实现并通过四类数值核对、官方 7 类接口 GPU 小试和断点恢复检查；之后完成的 v42 缓存训练已按用户要求停止于 86 epoch / 7426 次更新，保留 best55 / update4730；原 100 epoch 作业不再运行。最新完整机器人检查及定向微调见下文 v43 记录。

[v43 夹持下移修正](docs/grasp_slip_v43.md)新增刚体切向力历史及局部网络增量保护，并采用连续纯 VBD 监督短程微调。所选共享主干 update5 在完整 GPU Piper / Franka 上的材料接触点相对下移分别为 9.170 / 0.286 mm；材料点指标包含变形；同一权重六例已完成 GPU 任务检查，视频汇总到 `outputs/direct_v43/final_videos/`。本地复现用 `configs/robot_validation_v43.json`，标称 3 子步、每个实际子步 A1+N1，夹布初段保留少量自适应细分；未切换稳定默认权重。

[夹布织物外观改进与细网格试验](docs/cloth_appearance_v44.md)增加织纹渲染、平整材料参考形状和可重建的网格/材料参数。视频在 `outputs/cloth_v44/videos/`；细网格仍有初段局部拉伸超限，只作效果预览，原 v43 稳定物理配置保留。

[布料材料与扭转课程](docs/cloth_material_twist_v46.md)新增 24 条扭转/回转、8 条同场景 Franka 抓布纯 VBD 轨迹，按整条轨迹划分训练和验证。独立扭转场景已完成模型整段推理和 VBD 对照；抓布候选仍未同时通过夹持、柔软程度和局部拉伸检查，未替换六例配置。整理后的视频及准确权重/验收说明在 `outputs/cloth_v46/final_review/`。

[布料动力学研究 v47](docs/cloth_residual_model_v47.md)记录联合微调、真实学生闭环与标签审计。最近完整 GPU 候选冻结原网络，仅训练新增法向弯曲读出：抓布保持夹持、独立扭转通过，但布面仍偏硬，未通过柔顺度检查。长窗口诊断发现近似反传梯度放大，现已将状态反传窗口与参数更新间隔分开做受控验证；不增加推理子步或网络调用，不切换默认模型。[闭环训练详细记录](docs/cloth_closed_loop_v47.md)保留失败试验与诊断边界。

[v48 连续汇聚与接触补偿诊断](docs/cloth_continuous_pooling_v48.md)保留固定主干预算，试验连续汇聚及独立接触读出。已审计 448 个抓布查询，另新增 304 个父版实际状态的独立 VBD 标注查询（含成功夹持和滑移/恢复输入，不是 304 条完整轨迹）。滑移比例接触读出与三步真实状态耦合短训后，完整 GPU 抓布保持夹持、自建扭转检查通过，布仍偏硬；视频与纯 VBD 参考汇总于 `outputs/cloth_v48/coupled_material_review/videos/`。扩大材料训练范围和局部运动速度标签试验均未改善独立验证，已提前停止；后者揭示微步末端速度与宏观运动存在监督尺度差异，只保留默认关闭的研究入口。原六例配置及默认权重保留。

[v49 官方 cloth_twist 专项](docs/official_cloth_twist_v49.md)已完成原版 2500 粒子、完整 11 秒的模型复现，保留零重力、原材料和双端驱动。原版 VBD 与实际模型状态出发的 VBD 续接共有 364/70 训练/验证查询；有限重叠接触方向历史修正后，完整终态与本轮几何检查 PASS。宏观卷绕接近，局部褶皱仍有差异；端到端约 0.212 FPS。视频为 `outputs/official_twist_v49/videos/03_own_native_side_memory_comparison.mp4`。**随后六例复核发现抓布和装袋回退，v49 仅保留为扭布专项成果，不能替换统一模型；六例默认权重未切换。**

[v54 联合运动监督与真实轨迹检查](docs/surface_joint_motion_v54.md)修正了训练／部署的累计时间步差异，补充 256 条独立 VBD 标注。最新小样本对照区分了同一步长求解收敛与细步流映射，发现原有限预算标签不能直接视为收敛教师。另增加默认关闭的 648 维共享特征材料适配通路，已通过零输出兼容与梯度检查，保持 3 子步、每子步 1 次网络调用。现有 V54 候选尚未通过完整抓布门禁；默认权重、固定门禁和远端仓库保持原状。

[v55 耦合教师校准与快速读出](docs/surface_teacher_calibration_v55.md)将校准扩到接触区与机器人，并完成两组材料三个阶段的 12 个起点对照。新的材料响应缓存使 200 次小读出更新约用 14 秒，但完整抓布仍失抓，候选已否决，默认权重未替换。

当前已完成上述原版场景验证的专项权重开窗命令如下。输出目录必须是新目录，窗口速度取决于实际推理速度。

```bash
WP_VBD_NEWTON_ROOT=.local/newton_pinned_25298 .venv/bin/python scripts/record_cloth_twist_model.py \
  --checkpoint outputs/official_twist_v49/train_own_continuation/best.pt \
  --output outputs/my_official_cloth_twist --frames 660 --device cuda:0 \
  --simulation-substeps 3 --duty-cycle 1 --execution-policy assembly \
  --self-motion-budget .008 --persistent-self-sides --test-final --window
```

此前自建悬垂布条的本地研究入口如下：

```bash
WP_VBD_NEWTON_ROOT=.local/newton_pinned_25298 .venv/bin/python scripts/run_cloth_twist.py \
  --mode model --checkpoint outputs/cloth_v46/endpoint_parent_contact.pt \
  --parameters outputs/cloth_v46/final_review/twist_parameters.json \
  --output outputs/my_cloth_twist --window
```
