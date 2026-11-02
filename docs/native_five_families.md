# 原生五类同场景装配

v222新增显式`elastic_rod_surface_joint_self_contact_v222`装配，不使用早期
五类窗口的简化杆能量。真实Newton资产含9个布料粒子、8个软体粒子、4个原生
ROD刚体、1个自由盒子、1个世界转动关节球体和地面。3条原生杆材质关系和
1条有限关节关系覆盖全部非FREE关节，旧joint数组为空，静态world只有一个。

所有实体共用粒子—刚体COM索引空间和一次惯性，装配tet/膜/弯曲、有限关节、
原生杆、刚刚/刚柔接触及粒子VF/EE自接触残差，送入同一648维共享模型。
原分辨率关系保留；网络参数和四轮修正预算不变。杆材质列、重力列与全场景
刚体列在完整正定度量中正交化；启用重力列时显式列预算为18。

固定点、关节绕转和杆ALM/Dahl历史在接受时共同提交，拒绝时保留原历史。
杆已有的完整已接受位姿同时作为弹性阻尼、接触旧点和自接触路径参考，避免
原生float32写回后各分支使用不同的上一时刻。旧纯杆和旧弹性路径保持原默认
入口；新组合必须同时启用`elastic_rod_self_contact`和原自接触配置。

`reports/elastic_rod_v222/operator_cpu.json`使用真实小资产核对完整merit梯度、
正定度量、列正交性、关系顺序、两步全648反向及原生重启/拒绝事务。
初始承力接触含30条cable—软体、14条cable—布料以及63条软体—布料自接触行。
约4688万参数有有限梯度，tet/膜/弯曲/关节/杆/刚刚/刚柔/VF/EE嵌入梯度非零；
本资产未激活drive/limit行，不能据此宣称其梯度覆盖。

实际四步原生推理验证摩擦0.35→0、弹性倍率1→2和质量倍率1→2均改变预测，
同一初态、同一832次检查点，VBD与优化调用均为0。
这只是参数响应证据，尚无该新混合资产的教师轨迹、训练资格或质量通过结论。
旧120体纯杆、非零COM/固定尾杆算子和旧自接触重启/拒绝检查通过。

窗口入口：

```bash
cd /home/oem/code/worldparticle
.venv/bin/python -B scripts/run_elastic_rod_live.py --device cpu
```

默认读取`configs/native_five_families.json`，可通过`--parameters`指定同格式
参数文件，或覆盖`--friction 0.6 --elastic-scale 2 --mass-scale 1.5`。
几何仍是上面的固定研究资产，三个倍率不是任意资产接口。运行报告与逐步
原生位姿自动存入`reports/native_five_families/`；Pause/Step沿用原生viewer。

GPU入口使用`--device cuda:0`，默认12GiB预算、25%占空比；若已有本项目GPU
计算或队列持锁则拒绝启动。当前GPU训练仍在进行，本轮仅执行CPU/headless
验证，未打开GL窗口或验证GPU画面。更长轨迹、混合训练、资产泛化、效果及
实时性仍须继续验证，不能计入新增官方训练覆盖。
