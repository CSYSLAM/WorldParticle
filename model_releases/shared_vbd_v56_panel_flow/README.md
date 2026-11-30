# v56 布料悬垂模型快照

这份快照保存了六个机器人 demo 复核时使用的完整推理权重。模型在悬空布料上用短时运动场修正局部形变，并用纯 VBD 数据拟合整体侧摆的恢复和阻尼。机器人抓持附近继续使用已有的接触处理。

权重由六个 Git 分卷还原。模型配置和 SHA-256 见 [配置](model_config.json) 和 [快照清单](manifest.json)，六个场景和 Cloth Twist 的实测记录见 [验证摘要](validation_summary.json)。Franka 抓布完成 4 秒 GPU 推理，241 个保存帧均未发现自穿越。严格的外观验收仍卡在尖折数量和法线一致性两项。

## 恢复权重并运行

从仓库根目录执行。Newton 固定到 `25298aea1691e060c86f95e8d2b773c898c006d3`，机器人资产位置可在 [场景配置](../../configs/robot_validation_panel_flow.json) 对应的运行脚本中查到。

```bash
python scripts/fetch_model_snapshot.py --snapshot model_releases/shared_vbd_v56_panel_flow
python scripts/verify_model_snapshot.py --snapshot model_releases/shared_vbd_v56_panel_flow
python scripts/run_robot_validation.py --recipe configs/robot_validation_panel_flow.json --scene cloth --device cuda:0 --execution-policy assembly --render
```

六个机器人场景可用同一配置批量录制。

```bash
PYGLET_HEADLESS=1 EGL_PLATFORM=surfaceless python scripts/run_robot_demo_suite.py \
  --recipe configs/robot_validation_panel_flow.json --execution-policy assembly --parallel-render \
  --output outputs/panel_flow_six_demos
```

完整录制官方 Cloth Twist 时可使用原版 2500 粒子资产、10 子步和 11 秒物理时间线。

```bash
python scripts/record_cloth_twist_model.py \
  --checkpoint model_releases/shared_vbd_v56_panel_flow/model.pt --device cuda:0 \
  --frames 660 --simulation-substeps 10 --execution-policy assembly --duty-cycle 1 \
  --self-motion-budget .005 --persistent-self-sides --test-final \
  --output outputs/panel_flow_official_twist
```

本次复核的 Twist 视频使用同一父模型推理得到的完整原步长轨迹。该无重力、无驱动关节场景中新加的布料修正处于失活状态，新快照实跑的前 24 帧位置逐位一致。
