# 资产、物理参数与窗口入口

2026-10-30：用户要求以“输入资产＋物理参数→原生窗口推理”为后续交付形式。已实现窗口基础设施；新的混合模型以 [architecture_v2.md](architecture_v2.md) 为准，当前窗口旧 pilot 不代表新结构已完成。

## 当前可运行项

新混合场景资产为 `assets/live/mixed_ground.json`，含关节、真正的自由刚体、软体、布和 cable。VBD 参考命令：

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
| plane particle_mu/ground_mu | 粒子—地面当前采用双方算术平均；`--friction` 同时设置两端 |
| plane ke/kd | 法向接触罚刚度与阻尼；不是物体弹性。材料 damping 当前仅支持零值 |
| activation_radius | 数值接触激活偏置；当前粒子物理面为节点所在表面，与候选 gap 分开 |

静态 OBJ 布、tet_npz 软体、参数网格、rod 点列和简单机构由 `assets.py` 构造。窗口只使用静态模型构造和渲染，完整 SolverVBD 的构造与 step 被禁止；不读教师轨迹。body 位置以世界质心为模型状态，渲染时转换回 body origin。

旧窗口的平面接触只实现粒子接地；新混合参考的 body/rod 接地由 VBD 离线运行。新的 body/rod 旋转路径可行层和新结构的混合部署尚待接通。

## 确定性与运行证据

窗口启用 PyTorch 确定性运算及固定 CUBLAS 工作区；merge 采用排序/前缀和，避免浮点 atomic 聚合以及动态形状的确定性 scatter 与 CUDA capture 冲突。没有引入稠密 N×N merge trace。默认 CUDA graph 重放同一学习步，`--eager` 可对照。

`scripts/verify_live_runtime.py` 比较平面法向/摩擦力与固定 Newton 局部函数、零摩擦切向力、物理平面限步、eager/CUDA 重放和快照内存归属。FP32 位置/四元数容差 1e-6，速度/角速度 2e-5，逐字段记录实际误差；初次混用量纲的阈值失败和 PyTorch 确定性索引/capture 问题均保留在 `reports/live_v2/initial_failure/`。这些是运行层检查，不是新结构或长期精度验收。

首次扩展教师到 2 秒时发现低刚度软体反转，最低 detF 约 −0.24，训练停止并保存失败；把该悬挂资产的刚度范围提高 10 倍后重新生成，新数据生成器检查整条轨迹的 tet 合法性，不裁剪标签。无接触旧四类的回归报告另存 `reports/live_v2/regression_v1/`，未覆盖用户重跑后的 `reports/pilot_v1/`。
