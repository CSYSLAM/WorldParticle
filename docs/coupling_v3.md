# 首个跨类型附件场景与条件化共享模型

2026-10-30。本轮继续 [粗响应实验](mixed_coarse_v2.md)，把真实跨对象载荷接入同一份共享模型。最终候选为 `mixed_conditioned_v4`，109332 参数；`coupling_v3` 是本轮研究目录名，不是所有候选的模型版本号。

## 运行

```bash
cd /home/oem/code/worldparticle
./run-coupled-live.sh
# 同一份权重，断开连接
./run-coupled-live.sh --set attachments.0.stiffness=0 --set attachments.1.stiffness=0
# 同一份权重，原来的五类独立接地资产
./run-coupled-live.sh --asset assets/live/mixed_response.json
```

资产为 `assets/live/mixed_attached.json`。保留 joint、rigid、softbody、cloth、cable 五类；两个布料节点与自由刚体的局部锚点连接，产生双向力和偏心力矩。界面可改弹性、质量、摩擦及附件刚度，点击 Apply parameters + reset 应用。鼠标外力也进入共享推理。

默认 checkpoint 为本地 `checkpoints/mixed_conditioned_v4/shared.pt`，SHA256 `5c618135c1039dfb00d809f2e6642af393a343dbccca1a8e809a2522e7de41bb`。旧 v1/v2 入口和权重保留。新契约允许原 `finite_elastic_plane_ipc_v1` 作为零附件子集；未声明物理契约的默认 ALM 资产仍不兼容。

这是在线推理，完整 SolverVBD 构造与 step 在窗口进程中禁止，未读教师轨迹。物理步长仍为 1/120 s，默认循环 2 秒段。当前尚未达到 1× 物理实时或正式加速目标。

三份原生窗口分别验证连接、原独立资产、零摩擦＋250 N/m 附件，各完成 240 步并加载相同权重。默认窗口约 22 FPS，推理 p50 36.6 ms/步，模拟/墙钟约 0.18×。`Attachment k (N/m)` 是统一附件刚度控件；高级面板可逐连接修改。

## 物理与约束

契约为 `finite_elastic_plane_attachment_v1`。附件能量 `E=0.5*k*||x_body+R*r_local-x_particle||²`，`k` 单位 N/m；本轮附件阻尼为零，没有隐藏 ALM/历史。body-local 锚点导出时转换到 COM 坐标，锚点不创建新 DOF。Jacobian 同时分配粒子平移、刚体平移和偏心力矩；保留跨端点 GN 块。对照固定 Newton 局部函数的力、力矩和 6D 自块，误差小于 1e-6；能量方向导数误差约 3.9e-11。

正刚度、两端都可动的附件才合并动态交互分量。数值接受、信任半径和真实平面路径限制按合并后的分量处理；tet 前缀限制也作用于其所在交互分量。零刚度撤销力与连接。固定锚点不连接独立动态分量，关系归属选择可动端，公共静态世界不充当通信中继。

本场景**关闭物体间碰撞和自接触**，通过明确的 shape 过滤与 particle-collision flags 实现；地面接触保留。当前跨类型能力是双向附件，不是动态接触的替代实现。一般网格 CCD、默认 ALM 历史、更多关节及复杂接触仍未覆盖。

## 结构与训练结果

沿用完整残差驱动、3D/6D 小块和正定粗响应。在实体编码上增加 4832 参数的有界残差 FiLM，输入 incident 关系的物理参数摘要、关系类型、接触激活与局部度数。它只调制响应系数，不修改用户材料、不额外输出位移 bias。最后层零初始化，最初行为与原权重精确相同；完整 R=0 仍严格零更新。

固定实体屏蔽条件调制，避免共同 ghost 的材料聚合泄漏到其他对象。独立测试验证零初始化等价、任意非零调制下的零根、通过静态世界的隔离及有限反向；没有据此宣称整网 SE(3)/单位/网格不变。

本轮保留三个重要结果：

| 阶段 | 默认耦合 demo 布料 RMSE/L | 断开后的布料 RMSE/L |
| --- | ---: | ---: |
| 4 步展开训练的全局粗模式 | 5.35% | 0.33% |
| 12 步展开精调 | 2.03% | 8.13% |
| 旧任务回放＋条件化候选 | 3.51% | 1.77% |

较长展开改善耦合轨迹，同时暴露旧任务遗忘；不能只报告其中一侧。另一个局部附件 cluster 候选未改善验证分数，未作为默认。最终按连接/独立两份 validation 的平均分选择权重，接受两侧的折中。

最终同一权重独立完成默认、validation、development、断开附件四组各 240 步。耦合 validation 的刚体/布料误差约 2.81%/2.73%，development 为 4.06%/4.16%，L=0.4 m；其余三类最大约 0.14%。这些是首个受限场景的开发结果，不是全部官方 demo 或新未触碰测试验收。

## 数据与回放

新增 10 个同拓扑参数场景，8 train / 1 validation / 1 development，240 步，附件刚度覆盖 250–4000 N/m。64/128 教师对照、平面间距和 tet 检查通过。另生成刚度零的反事实参考，未用于训练。

回放只使用原 v2 数据的既有 train/validation 划分，未把反事实或 development 加入训练。最终共 16 train / 2 validation，测试行加载前跳过。不同连接拓扑各缓存一份训练 CUDA graph，公用权重、优化器和稳定梯度缓冲；载体独立于不可变源场景。结束时验证所有源静态参数指纹保持一致。

首轮多图缓存曾复用源场景对象，已停止并排除该无效试跑；日志、无效报告及说明保存在 `reports/coupling_v3/diagnostics/invalid_replay_alias/`，权重另存在本地忽略目录，未用作最终结果。源 NPZ 与此前模型未改变。

## 实际双向响应

给刚体施加 1 N 外力，布节点下一步改变约 0.164 mm；给布节点施力，刚体改变约 0.075 mm。其他独立分量的差异为零。附件刚度设为零后，刚体外力对布料的影响为零。

2 秒后，连接相对断开使刚体水平位置减少约 11.1 cm，VBD 参考减少约 12.4 cm。有限刚度下附件 gap 非零属于物理柔顺，不强制投影到零。快照、重排、批次隔离、固定位置/姿态和 eager/CUDA 对照另存运行报告。

![连接与断开的模型和参考对照](../reports/coupling_v3/conditioned/evaluation/attachment_effect.png)

复现入口为 `scripts/verify_attachment.py`、`verify_coupled_scene.py`、`verify_material_conditioning.py`、`evaluate_coupling.py`。全部阶段配置、负结果、参数/权重身份与运行证据保存在 `reports/coupling_v3/`；阶段内 checkpoint 的 step 是该阶段更新数，不能当作从随机初始化累计的总步数。

下一项在此双向附件和混合模型基础上实现动态物体接触，再扩展刚柔/柔柔/rod、自接触及官方 demo 数据。已有归一化、几何保护和共享权重不自动覆盖那些行为。
