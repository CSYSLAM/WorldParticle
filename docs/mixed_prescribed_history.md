# 混合系统中的规定刚体位姿历史

`massless_commands_v122`将原控制器提供的质量零刚体位姿，与弹性粒子、有限表面接触及粒子VF/EE自接触放在同一共享求解通路中。它是当前纯VBD范围内的规定边界，不接入其他动力学求解器。网络参数、四轮物理/神经预算及原几何证书不变。

当前实现要求该资产的全部刚体质量和逆质量为零、原flags为DYNAMIC、原关节为无驱动FREE。其他质量、关节或控制组合仍需单独实现和验证，不能据此标为已支持。导出器通过`prescribed_massless_bodies=True`、原生入口通过`--prescribed-massless-bodies`显式启用。原Newton模型的flags、质量、惯量及控制器均不改写。

节点索引仍为`particle[0:n] + body[n:n+b] + world[n+b]`。元数据必须同时声明：

```text
prescribed_pose_history = accepted_com_pose_v30
prescribed_rigid_ownership = massless_commands_v122
prescribed_rigid_node_ids = [n, ..., n+b-1]
```

规定刚体没有响应DOF。粒子继续只有三个平移DOF，不能因复用刚体历史而启用角向DOF。规定表面进入其他可动对象的接触力和摩擦计算；其位姿由输入命令保持。解析形状的完整CCD不在本次验证范围。

## 每步的状态与输入

普通状态仍为COM位置`x`、单位四元数`q`（xyzw）、COM线速度`v`和世界角速度`omega`。原有`pin_x_prev / pin_initialized / joint_angle_prev`历史继续存在，另加入：

| 字段 | 单步形状 | 语义 |
| --- | --- | --- |
| `prescribed_x_prev` | batch × b × 3 | 上一已接受的规定刚体COM位置，米 |
| `prescribed_q_prev` | batch × b × 4 | 上一已接受的规定刚体单位四元数 |
| `prescribed_initialized` | batch，bool | 是否已接受过一次规定运动步进 |
| `input_prescribed_x` | batch × b × 3 | 当前控制器给定COM位置 |
| `input_prescribed_q` | batch × b × 4 | 当前控制器给定单位四元数 |
| `input_prescribed_v` | batch × b × 3 | 当前原生输入的COM线速度，米/秒 |
| `input_prescribed_omega` | batch × b × 3 | 当前原生输入的世界角速度，弧度/秒 |

数据文件中的历史字段加`history__`前缀，具有T+1个状态采样；命令有T个采样。`apply_pin_input`先应用粒子pin命令，再应用规定刚体的四个输入通道。两步训练只转移当前完整窗口，不以未来动力学标签替换当前状态或已接受历史。

材料起点同时恢复上一已接受pin位置和上一规定刚体COM位姿；法向阻尼、切向滑移及摩擦因而能感知移动表面。当前命令在本步所有内部提议中固定。接受后由新旧COM位置差和SO(3)相对旋转恢复输出速度，并提交位姿历史。拒绝时保留原历史、原生输出和步数。

首个物理调用遵循固定Newton的pose rebaseline：当`prescribed_initialized=False`，本次命令也作为材料起点，首次接受的规定速度为零。首次接受后才切换为真实的上一接受位姿。数据初值可以同时保留原生aux中的资产初始位姿；不能仅因初值不同就伪造第一步速度。

## 已执行的检查

`reports/mixed_prescribed_v122/physics_and_native_cpu.json`使用两层固定边布料和一个质量零、非零COM的规定球体，验证了移动表面的正摩擦牵引、完整移动DOF上的merit/残差方向导数、非零共享梯度、四步原生位姿、重启及超预算拒绝。缺失历史、非单位历史四元数和粒子充当刚体owner均拒绝。旧自接触和原有90步规定刚体检查也通过。

`reports/mixed_prescribed_v124/shared_648_physics_and_native_cpu.json`对同一混合检查使用实际648维、46882811个活跃参数的共享权重，结果通过。上述检查均无优化更新，也不是完整扑克任务或GPU资源验收。

原扑克2400调用的独立源审计在`reports/poker_cards_v120/`，已核对其首步rebaseline及后续速度恢复。新的合格数据由`prepare_self_contact_tape.py --prescribed-massless-bodies`同时核对原位姿输出、aux历史、输入速度连续性、原控制/材料和原版最终断言。旧两秒记录的末态速度断言失败，保留在`reports/poker_cards_v122/source_two_second_final_failure.json`，未写成合格数据或加入训练。

`reports/poker_cards_v123/`记录了新CPU原参数、10迭代、六秒/7200调用的源最终检查、独立规定历史审计、完整运动容量及数据资格。粒子端点最大位移1.224mm、规定刚体命令最大0.417mm，均小于显式4mm预算。通用粒子运动报告中的pin命令为0；这不代表规定刚体不动，其移动量由独立刚体源审计记录。合格数据不代表全部候选查询、共享反传、GPU资源或模型轨迹通过；接触阶段还须检查运动球自身的载荷。

重复混合CPU检查时，使用一个不存在的报告路径：

```bash
.venv/bin/python -B scripts/verify_mixed_prescribed_history.py \
  --checkpoint checkpoints/shared_normal_648_v118/shared_step_000584.pt \
  --report .local/manual_checks/mixed_prescribed_cpu.json
```

源数据资格、完整共享反传、实际训练、完整原生轨迹、参数响应和实时性能各自记录；任何一项局部通过均不替代后续验收。
