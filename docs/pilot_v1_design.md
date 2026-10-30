# 首轮共享模型：结构、数据与训练契约

状态：已实现并完成首次 pilot 训练。它是通往 [demo 替代验收](acceptance_v1.md) 的诊断原型，不表示 51 个候选 demo 已通过。

## 本轮范围与离散目标

四类无接触、无材料阻尼场景：12 节点软体、16 节点布料、两刚体的简单转动关节（另有固定 world token）、四段 rod。拓扑分别固定，材料/质量/重力在给定范围内变化。h=1/120 s，每场景 48 个物理步，共 0.4 s。

监督来自固定 Newton 25298aea 的同 h VBD。每次教师物理步对数值乘子冷启动；材料是无历史弹性，没有接触/摩擦/Dahl。保存 x、XYZW quaternion、world COM 线速度、world 角速度和教师角度分支诊断；不存在把接触历史补零后冒充完整支持的问题，因为该 pilot 明确不启用接触或历史本构。

每类的第 0 个诊断场景用 64 和 128 次教师迭代各生成完整轨迹。位置对照已通过预设 0.002 L 的 pilot 检查；这不替代全支持域的教师精度、时间步收敛或多圈关节验证。当前监督不混入小 h 聚合标签，也不对不同的近似物理方程强制施加零残差 loss。

## 统一输入和模型

实现位于 `src/wp_vbd/`。运行时只依赖 Torch/NumPy，Newton 仅在独立的 `generate` 命令中导入。

| 模块 | 首轮实现 |
| --- | --- |
| 静态场景 | 独立 DOF、mass/inertia、movable/type/object/component、参考几何、完整 tet/tri/弯曲/joint incidence、逐关系材料 |
| 状态 | `State(x,q,v,omega)`；q 为 XYZW，速度以 world COM 为参考；固定 DOF 显式 mask |
| 类型 tokenizer | 四个小型类型 encoder，编码到共享 96 维隐空间；原始状态、惯性目标差、局部物理提议、质量惯量与参考几何 |
| 关系 tokenizer | 四面体、三角面、四点弯曲和 joint 各自完整参与块编码，再按 incidence 回传，不压成单一粒子边 |
| 条件化 | 逐关系材料直接输入；实体质量/惯量/h 通过有界 FiLM 调制；未输入场景 ID 或轨迹帧号 |
| 共享 encoder | 两层 self-attention＋层次合并；仅同 object/type 合并，按几何坐标规范排序后匹配；weighted centers 不创建 N×N source trace |
| 隔离 | attention 按结构交互 component mask；batch 维度独立；无接触 pilot 不推断尚未接近的碰撞关系 |
| decoder / heads | 一层原分辨率查询 coarse latent 的 cross-attention、局部关系旁路；四类 head，节点输出 3D 修正，body/rod 输出平移及切空间旋转 |
| 展开 | K=2，共享权重；本步惯性目标固定，每轮重算局部提议；首轮零初始化 head，omega=0.5 |
| 提交 | quaternion Exp 更新保持刚体姿态；v=(x_next-x_start)/h，角速度从接受的相对旋转恢复；一次提交物理步 |

本模型从零训练，是 WorldParticle 三阶段思想的研究变体，不加载原始 checkpoint。它保留层次 token 编解码，但没有沿用原版基于任意输入序号的 merge 分组，也没有宣称线性复杂度或严格旋转等变。

## 物理分支和几何边界

- 节点：稳定 Neo-Hookean tet/膜力和正定化局部块，及 dihedral 弯曲能量；力的方向导数和内部力平衡已用独立双精度检查验证。块 B 的构造停止梯度，g 的计算保留梯度。
- body/rod：当前是有限弹性、小角度 joint 提议与局部度量，**尚未精确重现 Newton 的完整 compliant ALM 转动方程、finite-curvature rod 本构和所有辅助变量**。其误差由状态监督学习，不用该近似残差冒充原 VBD 方程的精确零点。本轮不把 P1/P2 整阶段标 PASS。
- 固定自由度严格 mask，body/rod 姿态始终由合法 quaternion 产生，不预测独立表面点。
- 当前几何层只检查 tet 线性提议路径的 determinant 三次多项式极小值，以有限次数缩小更新；这是无接触 pilot 的防反转 guard，**不是已验证的接触 DAT**，也不构成浮点下的正式安全证明。含接触场景明确拒绝。
- 本轮不支持非零材料阻尼、多圈状态、塑性、Dahl、驱动/限位、外部控制器和复杂混合接触。相关接口和任务仍按总目标继续实现，不将它们视为已经完成。

## 数据与训练

`configs/pilot_v1.json` 固定本轮配置。每类 8 个完整场景：6 train、1 validation、1 test，合计 32 场景、1536 个转移。相邻帧不会跨集合。验证/测试为相同拓扑上的未见参数场景，不能称为未见形状泛化。

数据在 `.local/pilot_v1/data/`，checkpoint 在 `checkpoints/pilot_v1/`；二者保留本地，manifest 记录逐文件 hash。报告和回放在 `reports/pilot_v1/`。训练类别轮换平衡采样，AdamW、FP32、梯度裁剪，监督单步及 2 步预测。选模只使用 validation 的单步与 12 步独立 rollout 组合分数；test 不用于选模。

模型共 352536 参数。本轮完成 1600 个优化步，最佳 checkpoint 为第 600 步。所有类型由同一份 `shared.pt` 服务，类型 encoder/head 和共享主干都在这一份 checkpoint 内。

## 验证与实际结果

`verification.json` 记录非零 head 下的前后向有限性、固定 DOF、节点重排、batch 隔离、节点力方向导数、内部力平衡，以及终点合法但中间 determinant 归零的路径反例。零初始化不会被用来掩盖合并机制的问题。

最终测试将 Newton 导入阻止，并毒化未来教师状态再运行前缀，确认推理只依赖初始状态和自己的预测。四类场景均完成 48 步，无非有限数或接受失败；位置轨迹 RMSE/L 分别约为：软体 6.68%、布料 5.50%、关节 1.62%、rod 3.11%，L=0.4 m。与仅局部物理分支相比均有改善；仍有累计形变/弯曲误差，0.4 s 结果不能说明长期稳定。

并排 GIF 和终帧图以相同尺度显示真实 VBD 轨迹与模型预测。仅局部物理＋两个同步更新的基线不等于生产预算 VBD；本轮没有加速结论，也没有将结果计入官方 demo 的通过清单。

## 复现

日常测试已经训练好的模型（不重新生成数据或训练）：

```bash
cd /home/oem/code/worldparticle
./run-shared-pilot.sh verify
./run-shared-pilot.sh
```

第二条命令默认执行 evaluate，保存四类对照 GIF/PNG、推理轨迹和 `reports/pilot_v1/evaluation.json`。`checkpoints/pilot_v1/shared.pt` 与 `.local/pilot_v1/data/` 都必须保留在本地。终端最后显示 `PILOT_EXECUTED`，表示四类 pilot 完成推理，不等同于全部官方 demo 通过。

完整生成/训练命令：

```bash
uv --cache-dir /tmp/worldparticle-p0-uv run --no-sync --offline --project /home/oem/code/engine/newton python -B /home/oem/code/worldparticle/scripts/run_pilot.py generate
uv --cache-dir /tmp/worldparticle-p0-uv run --no-project --python /home/oem/code/worldparticle/.venv/bin/python --offline python -B scripts/run_pilot.py verify
uv --cache-dir /tmp/worldparticle-p0-uv run --no-project --python /home/oem/code/worldparticle/.venv/bin/python --offline python -B scripts/run_pilot.py train
uv --cache-dir /tmp/worldparticle-p0-uv run --no-project --python /home/oem/code/worldparticle/.venv/bin/python --offline python -B scripts/run_pilot.py evaluate
```

下一轮优先解决长 rollout 的分布偏移和 body/rod 的本构/惯性提议误差，再接入最小官方 demo 的替换接口与单独验证的接触层。
