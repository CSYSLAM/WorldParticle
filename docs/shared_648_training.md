# 648维共享模型的当前测试入口

正式目标仍是固定Newton版本的全部51项VBD相关demo。当前权重只实际训练了
32项；完整轨迹效果、材料泛化和实时速度仍需继续逐项验证。

共享网络宽度648、12头注意力、6层编码/4层解码，活跃参数46,882,811。
当前冻结第468次快照含468次优化调用，其中465条正梯度且实际改变参数。
v92已完成524次调用，最终保留通过32项扩展筛选的468次权重；524次在旧软刚
场景的一个对象上略超开发上限，未选用。第252次快照
已有原生窗口及完整6秒自由刚体验证，当前交互入口固定加载：
`checkpoints/shared_normal_648_v88/shared_step_000252.pt`。
第468次为最新冻结开发选中权重：
`checkpoints/shared_normal_648_v92/shared_step_000468.pt`；其原生质量按权重另验。
终态推理导出为`checkpoints/shared_normal_648_v92/shared_strict.pt`，与468次
快照的全部306项模型张量逐元素一致。真实计数见
`reports/shared_normal_648_v92/training_coverage.json`。后续续训从468次Adam/
RNG恢复，不继承其后56次未选中调用。
旧32维模型的30项训练与质量记录不计入新模型。

第358次已完成独立CPU自由刚体完整6秒，原终态断言PASS；约3.89FPS、
0.0648倍物理实时。首次翻转与原VBD相同，后续翻转有相位差，整段stem
cosine RMSE为0.505（此前252次0.332），因此保留252次作为已开窗默认。
原生报告、独立测量及对照图见`reports/shared_normal_648_v90/dzhanibekov_step358_*`。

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

第252次关节CUDA窗口2帧约0.401FPS；同权重CUDA无窗8帧约0.429FPS。
第200次抓取CUDA无窗2帧约0.109FPS，上述抓取命令仍固定使用已短测的第200次。
第252次自由刚体CPU完整360帧/6秒通过官方翻转及质心断言，约4.33FPS、
0.0722倍物理实时。独立同资产同h原VBD对照的首次翻转同为1.617秒，末态
转动能量比分别0.436/0.442；后续翻转有相位差。均不把原终态PASS等同于
全部物理、视觉、参数及速度验收。推理不调用完整VBD，也不读取教师轨迹。

实验性`--neural-graphs`只缓存纯注意力块，物理预算和接受判据保持原样。
CUDA算子及8帧原生轨迹逐元素一致，但此次含启动开销配对总耗时18.64s /
20.40s（eager / replay），没有提速，因此默认关闭。

训练维持batch1、两步展开、25%工作占空比、12GiB进程预算，其中Torch分配器
上限10GiB，另预留2GiB给原生几何及库。窗口也使用同一显存预算；进程显存
由帧间采样监控，Torch上限之外的瞬时原生分配峰值不能靠采样保证硬限制。
v88新增104次更新的进程观测最高约7.31GiB。第304次的URDF/挂布CUDA
训练路径检查通过，后者含常驻Adam约7.83GiB；回放28项并新增这两项的
54数据/30项课程已完成358/412次开发筛选，最终选择412次。

完整接触行现在按物理身份与必要的几何键排序，所有候选及原生槽位映射均
保留，修复CUDA软接触行排列变化带来的末位浮点差。刚柔两步全主干CUDA
搬运复测中，CPU保留整条轨迹、仅传当前窗口与整条GPU轨迹的输出、历史、
loss和全部参数梯度逐元素一致；长轨迹案例进程采样10.35→6.20GiB，另含
移动固定点的案例也严格一致。后续可显式使用`--host-mixed-trajectories`。

自接触数据也支持`--host-self-trajectories`，保留全部位姿/速度、外力、控制及
已接受历史，只将两步所需的三帧送到设备。468次权重的完整软体落布CUDA
两步对照中，输出/历史/loss/所有共享梯度及全部碰撞候选逐元素一致，进程
采样7238→6144MiB；礼物CPU两步同样严格一致。这不是降模型宽度或裁候选。
纯粒子接触点跳过无效旋转、能量评估省去Jacobian、冻结零接触块省去特征分解；
三类真实CPU全主干和两类普通CUDA全主干均与9da96a1逐元素一致。
证据在`reports/particle_ports_v95/`。礼物1500/1800片段含Adam已完成CUDA
两步反传，进程采样约10.3/10.5GiB；2100片段的第二步仍被原接受判据拒绝，
未生成33项课程或增加训练覆盖，待修复该物理提议的步长问题。
分量物理度量Rayleigh缩放的运行时原型已让原四个CUDA片段全部通过，但这
改变提议策略，报告明确为实验。正式接入、配置迁移与原32项回归仍待完成，
不能将该实验或原NN权重相同当作33项训练/原生效果通过。
后续v96已完成正式默认关闭开关`--contact-metric-ray-step`及原四个CUDA
片段复验，CPU2100第二步仍失败。57数据/33项manifest在
`reports/shared_normal_648_v96/data_manifest.json`，尚未实际训练。迁移先运行
训练入口的`--development-only`，将全部计划demo与原开发上限比较并生成
独立报告；真实优化前会核对该PASS报告、父权重、manifest及完整源码哈希。
开关改变提议策略，模型参数及468次Adam/RNG保持，旧原生质量不跨配置继承。

关节候选的能量评估已补充跳过Jacobian的路径。一般关节、mimic、运动学
传送带、刚柔抓取四项真实CPU两步的状态、历史、接受选择、loss及全部
共享参数梯度，与不可变555231a完整Jacobian评估逐元素相同；见
`reports/shared_648_perf_v91/joint_energy_real_paths_cpu.json`。这项优化尚未
CPU验证不改变v90固定源码或物理预算。随后412次权重的CUDA两步全部状态
和梯度也逐元素一致；原生关节8帧/80子步与不可变555231a对照，轨迹逐元素
一致，18.887→16.873s（约1.119倍、0.474FPS）。这是短测，仍未实时。

下一轮课程入口已支持`--course coupled_normal`：在父30项回放之外准备
`multiphysics.example_rigid_soft_contact`和
`multiphysics.example_softbody_dropping_to_cloth`。两项均采用官方单一VBD
所有者配置，保留完整资产和接触候选，不冒充外部求解器交换已实现。
刚柔计划训练窗口800/900、开发窗口1100；软体落布计划训练窗口400/800、
开发窗口1600。每个计划窗口必须先在实际选中的父权重上通过CUDA两步完整
主干反传、非零动态耦合和含常驻Adam的12GiB预算检查，准备脚本才会生成
课程；软体落布还要求VF/EE两类embedding均有非零梯度。
这些有限窗口是接入阶段，不能替代后续整段采样、完整推演和材料参数验收。
412次父权重的六个CUDA片段现均已通过，含Adam进程观测约6.62/7.50GiB；
56数据/32项课程清单在`reports/shared_normal_648_v92/data_manifest.json`，
已实际续训并通过第468次扩展筛选，524次未通过同一开发上限，最终保留468次。

推理文件新增逐demo真实优化与正样本计数，避免旧数据集标签与新标签不一致
时误报未训练。混合原生入口在`--test-final`下执行原逐帧检查，并在终态失败
时返回失败状态及退出码。468次权重的DAT刚柔初始CPU1帧/4子步已执行这些
检查；约201s，仍为未训练迁移，不能当作完整效果或速度通过。礼物包装与
DAT刚柔两份完整CPU参考已准入，但尚未参加这份32项选中模型的优化。
