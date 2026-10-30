# 真实混合度量与粗响应实验

2026-10-30。延续 [粗模式探针](coarse_response_probe.md)，本轮把候选接到真实五类混合残差，使用原训练/validation 数据。既有工程留出和官方 demo 测试未用于这轮结构选择；默认窗口仍使用 `mixed_response_v1`。

## 物理接口

`FrozenMixedMetric` 保留惯性、滞后接触局部块和稀疏材料/关节关系的作用接口 H。tet 使用 μ 的 F 导数项与 λ+μ 的体积项；膜使用 μ 的 F 项、面积导数及受拉时正的叉积项；joint/rod 和布弯曲采用 GN 关系。H 是冻结的 SPD 预条件度量，**不是完整非保守残差 Jacobian**。完整 R 与旧求解器完全相同，不由 H 定义新物理。

稀疏关系执行 J v、正系数作用和 Jᵀ 分配，不构造全局矩阵。布弯曲由旧保守对角近似改为完整 GN 关系；其他区域的块对角与已审计旧度量相同。独立小规模稠密 oracle 检查包括活跃空间正定、逐块对角、粗矩阵、对称性、固定行、零残差及梯度。见 `reports/mixed_coarse_v2/metric_verification.json`。

粗基在每个明确交互分量上构造六个整体平移/转动模式；额外 patch 版本对节点做规范几何排序和分块，每块三个平移模式。固定行屏蔽。粗矩阵通过局部块和稀疏 incidence 交叠组装；没有保存稠密实体—pool 追踪。所有求解最多 6×6。静态拓扑准备在 capture 前完成，因子失败则整步不接受。

## 固定粗模式的负结果

同一份旧权重、K=4、同一 validation 240 步：

| 版本 | 布料位置 RMSE/L | cable 位置 RMSE/L | 推理 p50 |
| --- | ---: | ---: | ---: |
| 原共享模型 | 0.961% | 0.0337% | 33.0 ms |
| 物理整体粗模式 | 4.128% | 0.2872% | 41.2 ms |
| 整体＋patch | 5.855% | 0.2872% | 48.9 ms |

全部完整推进，表面间距和 tet 合法；误差与成本却变差。因此线性探针的成功不能直接推广为真实模型收益。平衡投影改变了旧权重所作用的残差空间，物理 GN 度量也不是非线性系统的精确逆。上述原因是需要进一步区分的解释，不能仅凭这组数据确定因果。

## 共享条件化与匹配训练对照

增加一个 518 参数的共享 coarse head，总参数 104500。四种已有实体编码器共享给粗 head；每个分量/patch 聚合其参与实体特征。head 给出六个有界正系数 a，初始约 0.034；以对角方式作用在物理 Gram 的 Cholesky 白化坐标内：

```
G = Zᵀ H Z,   Q = Z G⁻¹/² diag(a) G⁻¹/²ᵀ Zᵀ
P_balanced = Q + (I-QH) P_old (I-HQ)
P_additive = P_old + Q
delta = -P r
```

这里的逆平方根是按实际 Cholesky/对角尺度约定实现的因子，不是对称谱平方根。两种组合在固定特征/度量下都保留正性与零根；这不保证有限 K 的非线性 rollout 更准确。加性版本保持原局部作用，不执行平衡式中的两个额外 H 向量作用。

本轮各 400 次更新：平衡粗响应、加性粗响应、原结构继续训练。它们从相同 v1 权重开始，同学习率 1e-4、batch=8、horizon=4、相同场景抽样和独立于模型初始化的相同 batch seed。仅按 validation 48 步选权重，然后复核完整 240 步。训练在共享 GPU 上运行，训练耗时不能作为三者公平速度比较。所有权重单独保存，未覆盖 v1。

H、粗基和几何分支停止梯度，残差、共享编码器与粗 head 保留已验证的反向路径；不是对度量构造的精确高阶反传。当前显式参数仍通过物理 R/H 条件化，完整材料 FiLM、动态 merge 和跨类型接触仍待后续实现。

复现入口：

```bash
.venv/bin/python scripts/verify_mixed_metric.py
.venv/bin/python scripts/evaluate_mixed_coarse.py
.venv/bin/python scripts/run_mixed.py train --config configs/mixed_coarse_v2.json
.venv/bin/python scripts/run_mixed.py train --config configs/mixed_coarse_additive_v2.json
.venv/bin/python scripts/run_mixed.py train --config configs/mixed_coarse_v2_control.json
```

初始负结果在 `validation_comparison.json`；训练/选权重及后续完整 rollout 分别存放于 `trained/`、`additive/`、`control/`。是否升级默认结构由完整质量和成本共同判断，不用“多一个分支”代替实验证据。

## 已完成的结果

匹配训练的最佳 validation 分数：原结构继续训练 0.02664（保留初始权重）、平衡式 0.03040、加性式 0.003502。三项均完成 400 次更新；加性式选第 400 次，checkpoint SHA256 为 `01ca02cd80c647ba0cfc493f2aa17aebb6c8d93b2f222d32b23eed6d114b8286`。选择只使用 validation。

完整 240 步 validation：布料 RMSE/L 由 0.961% 降至 0.447%，自由刚体由 0.552% 降至 0.258%。对新权重关闭粗分支后，布料误差回升到 3.637%；这证明当前训练权重实际使用了该分支，不把不经重新训练的输出消融说成全部因果对照。

以前已观察的材料组合仅作选权重后的工程回归：零摩擦/μ=0.65 布料误差由 5.65%/0.68% 降至 2.01%/0.22%，五类均完整推进，未来轨迹毒化仍为零。零摩擦软体有轻微退化，由 0.0046% 变为 0.0293%，保留逐类型结果；这些不能当作新的未触碰测试。

K=1/2/4/8 都执行独立 240 步扫描，完整数据见 summary；训练预算仍明确为 K=4，不从增加 K 推断误差必然降低。新旧模型均通过 eager/CUDA、快照、重排、批次隔离和固定姿态检查。

实现复用同一候选的接触度量、tet 路径三次系数，并按需构造度量对角。优化前后记录的 validation 误差、间距、detF、接受步数和步幅完全相同，推理 p50 约从 39.8 ms 降至 36.6 ms。训练期间的争用测量归档，不用它比较速度。原生窗口仍未达到 1× 物理实时。

新候选窗口命令 `./run-mixed-coarse-live.sh`；旧 `./run-mixed-live.sh` 和 checkpoint 保留。汇总证据在 `reports/mixed_coarse_v2/summary.json`。这次结构改善不代表动态物体耦合已完成；下一项从 Newton 原生的粒子—刚体有限附件开始验证双向载荷。
