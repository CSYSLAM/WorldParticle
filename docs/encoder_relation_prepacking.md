# 编码器入口的活动关系打包

原有共享编码器已经按各 batch 活动关系的有序并集打包神经消息，但
`VectorInverseResponse.encode` 的材料归一化和层级关系特征在打包之前
仍处理完整物理候选矩阵。非重入 checkpoint 也保存这个完整输入，密集
自接触的两步、四轮展开因此承受与实际神经消息数不相称的开销。

当原消息编码器和层级编码器均启用 `compact_relations` 时，
`HierarchicalVectorResponse.encode` 现在先计算同一个活动并集，只在
本次调用的场景快照上替换神经布局，再归一化和保存 checkpoint 输入。
全活动时沿用原路径。`prepack_before_encode=False` 可作旧路径对照，
无需迁移模型参数或改变 checkpoint 配置。

调用方的物理布局、所有接触候选、实体、自由度、材料系数、完整潜在交互
组件和接受历史都保留。此快照不会根据活动关系重新划分物理组件。
下一次编码重新选择活动关系，不缓存上一次选择；前向后的拓扑替换
不会改变反向重算使用的布局或组件。并未删除物理接触行。

`scripts/verify_encoder_relation_prepacking.py` 对照旧路径与新路径：
32/648 维、全活动/稀疏/空/重新激活/不同 batch 活动、组件批处理、
有无 checkpoint，以及两次前向后替换原场景拓扑再反传。28 组输出、
输入和参数梯度逐比特一致，并实测归一化和 checkpoint 的关系行数
等于原活动并集，证据在 `reports/encoder_prepack_v178/neural_equivalence_cpu.json`。

完整2500粒子的扭布2000窗口也完成两步前向与反传，含常驻Adam、完整
648维共享主干。306个参数梯度槽、四个状态输出及接受历史与v176逐比特
一致；VF917/EE3395实际承载，反向额外几何查询为零。该次主机采样峰值
8.11GiB，单次观测不作性能保证。证据在同目录
`full_backbone_equivalence_cpu.json`、`twist_backward_cpu.json`和资源日志。

这组神经检查不代表密集滚轴反传、CUDA 资源预算、训练准入、完整原生
轨迹效果或实时性能。完整物理窗口和实际资源结果须单独记录。
