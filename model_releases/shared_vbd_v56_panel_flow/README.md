# v56 模型发布

本版包含六个机器人场景和官方 Cloth Twist 使用的同一套共享权重，以及两版 Domino Spiral 使用的刚体主干、静态支撑读出和切向接触读出。模型配置、分卷及 SHA-256 见[共享权重清单](manifest.json)和[刚体权重清单](rigid_contact/manifest.json)。两套权重均为推理快照。

## 环境和权重

从仓库根目录执行。使用 Python 3.12、Torch 2.7.1+cu128、Warp 1.17.0 和固定修订的独立 Newton checkout。

```bash
python -m pip install -r requirements-vbd-assets.txt
export WP_VBD_NEWTON_ROOT=/path/to/newton
# Newton revision: 25298aea1691e060c86f95e8d2b773c898c006d3

python scripts/fetch_model_snapshot.py
python scripts/verify_model_snapshot.py
python scripts/fetch_model_snapshot.py --snapshot model_releases/shared_vbd_v56_panel_flow/rigid_contact
python scripts/verify_model_snapshot.py --snapshot model_releases/shared_vbd_v56_panel_flow/rigid_contact
```

## 机器人

默认使用[已验证的场景配置](../../configs/robot_validation_panel_flow.json)。可选场景为 `franka`、`cloth`、`piper`、`w1`、`w1_dual`、`franka_rigid_cloth`。W1 和 Piper 可用 `--asset` 指定本地 URDF。

```bash
python scripts/run_robot_validation.py --scene cloth --window
PYGLET_HEADLESS=1 EGL_PLATFORM=surfaceless python scripts/run_robot_demo_suite.py \
  --parallel-render --output outputs/panel_flow_six_demos
```

六例完成了 GPU 推理。单角抓布的完整 4 秒记录中，241 个检查帧未检测到自穿越，尖折数量和法线一致性仍未达到严格外观门槛。

## 官方 Cloth Twist

原版 2500 粒子、完整 11 秒。在 GPU 上按每帧两到三个子步自适应推进，660 帧共调用网络 1360 次，通过官方终态断言及几何验收。

```bash
python scripts/record_cloth_twist_model.py \
  --device cuda:0 --frames 660 --adaptive-substeps --duty-cycle 1 \
  --persistent-self-sides --test-final --output outputs/panel_flow_official_twist
```

## Domino Spiral

两种摩擦配置各完成 5 秒 GPU 推理，均有 30 块骨牌依次翻倒。两版均保留局部解析接触修复，记录中 VBD 调用和切向解析回退均为零。各场景的实测结果见[验证摘要](validation_summary.json)。

```bash
rigid=model_releases/shared_vbd_v56_panel_flow/rigid_contact
for mode in nominal low_friction; do
  friction=()
  if [ "$mode" = low_friction ]; then friction=(--friction 0.65); fi
  python scripts/run_rigid_contact_live.py --demo contacts.example_domino_spiral \
    --checkpoint "$rigid/model.pt" --support-readout-checkpoint "$rigid/rigid_support.pt" \
    --rigid-tangent-readout-checkpoint "$rigid/rigid_tangent.pt" \
    --device cuda:0 --frames 300 --simulation-substeps 5 \
    --causal-history --repair-rigid-overlap --stabilize-static-support --no-packed-static-support \
    --headless --skip-caller-collision --test-final "${friction[@]}" \
    --report "outputs/domino_$mode.json"
done
```
