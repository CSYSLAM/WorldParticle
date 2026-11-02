# 648维共享模型的当前测试入口

正式目标仍是固定Newton版本的全部51项VBD相关demo。当前权重只实际训练了
26项；原生短测证明入口能执行，完整轨迹效果、材料泛化和实时速度仍需继续。

共享网络宽度648、12头注意力、6层编码/4层解码，活跃参数46,882,811。
本轮200次优化调用中有199条正梯度且实际改变参数，冻结第200次权重：
`checkpoints/shared_normal_648_v84/shared_strict.pt`。
数据和真实训练计数见`reports/shared_normal_648_v84/training_coverage.json`。
旧32维模型的30项训练与质量记录不计入新模型。

从仓库根目录打开官方关节场景：

```bash
./run-shared-648.sh
```

同一权重改变关节参数后打开窗口：

```bash
./run-shared-648.sh --joint-linear-ke 500000 --joint-angular-ke 500000 --friction 0.6
```

刚柔抓取窗口：

```bash
.venv/bin/python -B scripts/run_mixed_contact_live.py \
  --checkpoint checkpoints/shared_normal_648_v84/shared_strict.pt \
  --demo vbd.example_vbd_gripper_soft_triangle --surface-joints \
  --device cuda:0 --gpu-memory-gib 12 --frames 300 \
  --report .local/manual_shared_648/gripper.json
```

抓取报告路径必须不存在。参数可使用`--friction`、`--contact-stiffness`、
`--contact-damping`和`--elastic-scale`。参数存在于物理输入和共享特征中，
但这些参数的新组合尚未完成独立质量验收。

关节CUDA窗口的2帧短测约0.269FPS，抓取CUDA无窗2帧约0.109FPS。
均未调用完整VBD求解或读取教师轨迹；这只是启动短测，不能当作完整任务或
稳定吞吐测量。当前窗口会很慢，尚未达到用户要求的实时推理。

训练维持batch1、两步展开、25%工作占空比、12GiB进程预算，其中Torch分配器
上限10GiB，另预留2GiB给原生几何及库。窗口也使用同一显存预算；进程显存
由帧间采样监控，Torch上限之外的瞬时原生分配峰值不能靠采样保证硬限制。
本轮后180次更新观测最高约5.23GiB；两项待加入的大刚柔完整资产反传探针
约6.94/5.38GiB。后续资产仍须逐项验证，不能据此外推全部51项。
