# 完整参考轨迹中的常量字段共享

`--compact-reference-constants` 是自接触训练窗口验证器的可选主机存储策略；共享训练
入口对应 `--host-self-trajectories --compact-host-reference-constants`。默认不启用，
不改变模型配置或权重。课程若声明该资源策略，训练入口会拒绝遗漏对应选项。

仅当某个状态、输入或历史字段在整个时间轴上逐字节完全一致时，才保存一帧并通过
Tensor的expand视图表达原完整形状。扫描有界分块，保留每一帧、原dtype、符号零
和完整字段结构；末帧微小差异也不能折叠。不按数值容差比较，不压缩精度，不裁剪
初始瞬态，不合并动态物理自由度。参考Tensor只读，工作状态仍按原方式独立构造。
GPU每次仍只接收完整的两步因果窗口，完整参考的共享存储限于CPU。

`reports/reference_storage_v172/rollers_full_array_equivalence_cpu.json` 对原3600步
滚轴数据的每个状态/输入/历史字段逐帧核对全部字节。参考逻辑大小仍为约3.136GiB，
实际Tensor存储约1.105GiB，减少约2.031GiB，主要来自q、omega和零外力/力矩。
原始npz和教师资格没有变化，启动大位移及全部控制历史仍完整保留。

同一检查还覆盖float64/float32/int64/bool、符号零变化、末帧subnormal变化、
Fortran内存布局、零维特征、单帧/空时间轴、正常窗口切片和工作副本隔离。
物理场景几何、临时归档加载量、网络激活及分配器开销不包含在Tensor存储统计内；
完整网络梯度和密集场景CPU/GPU峰值需要另行验证。
