# 五类混合模型的证据

运行入口与范围见 [运行契约](../../docs/mixed_response_v1.md)。这些报告支持首个有限弹性、独立接地混合场景，不代表全体官方 VBD demo 或整个研究验收通过。

| 文件 | 用途 |
| --- | --- |
| data_manifest.json | 10 个参数场景、数据哈希、64/128 教师对照与合法性 |
| verification.json | 完整 joint/rod 残差、耦合块、力矩/能量和旋转平面路径 |
| training.json / training_refinement.json | 基础训练与未改善验证分数的后续精调 |
| evaluation.json | 排错时已观察过的 development test，不作为未触碰的最终测试 |
| frozen_test/data_manifest.json | 另存两份新材料组合；在推理前冻结输入 |
| frozen_evaluation.json | 同一 checkpoint 的 240 步独立推进、逐类型误差、几何和摩擦对照 |
| ablation.json | validation 场景上的输出分支消融；当前局部倍率是主要收益 |
| parameter_response.json | 训练参数对的软体/rod 材料响应诊断，不能冒充留出泛化 |
| runtime_verification.json | 重排、批次隔离、固定 DOF、快照和 eager/CUDA 对照 |
| capsule_contact.json / contact_mixing.json | 对照固定 Newton 局部函数，完整 VBD 未在推理调用 |
| window_final.json / png | 第 1600 次权重、240 帧真实原生窗口；加载时保存 checkpoint 哈希 |
| window_parameter_override.json / png | CLI 同时改变材料与摩擦的窗口检查，非独立性能基准 |
| identity.json | 权重/数据身份、各类型模块更新量和最终源码快照 |

`diagnostics/` 保存失败日志及原配置。三档候选步长失败后最终明确使用五档；没有忽略失败样本继续训练。`window_training_smoke.json` 来自训练争用 GPU 时的早期窗口，它的旧实现曾在退出时才计算路径哈希，因此该字段不能识别实际载入权重；原字节保存在 diagnostics，最终窗口已修正为加载字节时取哈希。

训练数据与 checkpoint 位于本地 `.local/mixed_response_v1/`、`checkpoints/mixed_response_v1/`，按仓库忽略规则保存，不随 Git 提交。所有计时都未用于声称相对生产 VBD 的加速；物体间接触、自接触、默认 ALM 历史及完整官方 demo 清单仍未实现。
