# 粗响应实验

[结构与结果说明](../../docs/mixed_coarse_v2.md)。`metric_verification.json` 是真实状态的稠密 oracle 对照；`validation_comparison.json` 是固定粗模式的初次负结果。`trained/`、`additive/`、`control/` 各保存匹配的 400 次更新和选权重，未覆盖 v1。

`summary.json` 汇总身份、消融、K 扫描和范围。最终候选在 `additive/`：完整 validation、关闭粗分支的对照、旧材料组合工程回归、原生窗口及运行检查。旧材料组合此前已经被观察过，只作选权重后的回归，不是新的未触碰泛化测试。`pre_optimization/` 保存操作复用之前的记录；数值输出未改变。平衡版完整 rollout 的计时与训练争用，明确排除性能比较。

模型仍只有五类独立接地，未把静态地面当成跨对象通信。当前不存在完整官方 demo、动态接触、自接触或物理实时/加速验收声明。数据和权重在本地忽略目录；配置和各输入/权重哈希随报告保存。
