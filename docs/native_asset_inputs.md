# 静态资产、物理参数与共享模型窗口

入口已接到当前648共享网络及原生Newton ViewerGL。资产文件描述静态几何、
质量/材料/摩擦、关节和初始状态；步进独立查询几何并调用网络，不构造或调用
完整VBD，不读取教师轨迹。物理内容选择已有适配器，不按资产名称换权重。

当前默认仍为冻结832/40项的稳定推理检查点。主训练已选963/42项并导出，
后续训练继续；新资产没有因此增加训练覆盖。以下是接口与迁移预览，完整
效果、不穿模及实时性能继续按`demo_plausibility_acceptance.md`验证。

## 开窗命令

```bash
cd /home/oem/code/worldparticle
./run-native-asset.sh --device cpu --software-rendering \
  --asset assets/live/native_five_families.json
```

CPU使用软件OpenGL，可与当前GPU训练并行，实际推理较慢。GPU计算槽空闲后：

```bash
./run-native-asset.sh --device cuda:0 --asset assets/live/native_five_families.json
```

全42项963权重已有两组材料的完整5s记录及真实原生窗口检查；下面的明确研究
配置已实测可运行。300步对应5s物理时间，CPU约两分钟；实际窗口约2.5FPS，
尚非实时。该配置显式使用h=1/60及两个研究开关，不等同于默认h600课程验收：

```bash
./run-native-asset.sh --device cpu --software-rendering --frames 300 \
  --checkpoint checkpoints/shared_normal_648_v220/shared_step_000963.pt \
  --set objects.1.material.mu=1000 --set objects.1.material.lambda=1000 \
  --set simulation.dt=0.016666666666666666 --set simulation.substeps=1 \
  --protect-complete-response --max-query-motion 0.08
```

同一配置将mu改为100、lambda保持1000时变形更明显，完整记录仍无tet反转及
已检查对的严格穿越；这是具体材料响应观察，不能推广成任意材料保证。
实际截图为`reports/native_response_v278/selected42_window_cpu.png`。

GPU默认12GiB进程预算、10GiB Torch分配预算和25%计算窗口占空比，并在导入
设备库前取得公共所有权锁。CPU推理若使用硬件OpenGL，也必须取得这个锁。
已有项目GPU任务时会明确拒绝硬件窗口，CPU软件窗口可用。

参数可以直接编辑JSON，也可在启动时覆盖已有字段：

```bash
./run-native-asset.sh --device cpu --software-rendering \
  --set contact.friction=0.65 \
  --set objects.1.material.mu=200 \
  --set objects.1.material.lambda=200 \
  --set objects.3.material.density=2000
```

默认300帧，每帧10个1/600s物理子步。`--frames`设置帧数，`--substeps`覆盖每帧
物理步数；Pause/Step/鼠标施力沿用原生viewer。参数在构造时应用，修改后重新
启动会重建模型和历史。`--physics-only`运行相同预算的物理消融。

当前还有两个默认关闭的研究开关：`--protect-complete-response`保护完整物理
粗空间的有限轮响应，减少额外耗散；`--max-query-motion 0.08`允许C222混合
资产在每个物理步开始前选择最大80mm的完整检测包络，每步只查询一次。
后者拒绝训练及外部求解器重启。二者尚未完成全部官方场景及GPU准入，
实际范围与失败记录见[研究设计](architecture_v32_complete_response_query_envelopes.md)。
独立材料响应资产为`assets/live/native_small_pendulum.json`和
`assets/live/native_friction_slide.json`；它们的检查结果不增加正式训练覆盖。

## 格式与物理含义

顶层使用`schema: native_shared_asset_v1`、`objects`、可选`joints`，其余字段见
`assets/live/native_five_families.json`。文件引用相对资产文件目录解析。
世界单位为m、kg、s，四元数为xyzw；关节局部帧也用七个位置/四元数分量。

|对象|几何输入|物理参数|
|---|---|---|
|cloth|grid的分辨率/尺寸，或OBJ三角面|膜stretch/area、bending及阻尼；grid按节点mass，OBJ选择节点mass或areal_density|
|softbody|grid，或NPZ的vertices(N,3)/tets(M,4)|Lamé mu/lambda、density、damping；也可明确选择young_modulus/poisson_ratio|
|rod|至少三个polyline点、radius|原生stretch/shear/bending/twist刚度、各自阻尼、density和friction|
|rigid|box、sphere、capsule|density或mass；可显式给mass、质心和SPD惯量；摩擦、法向刚度/阻尼和margin|

粒子半径为`particle_radius`，`pins`是对象内部的粒子索引。rod可以给
`fixed_segments`。刚体可标记`fixed: true`作为静态物体。刚体名称可被关节引用，
rod段用`name:0`等引用；对象名不能含保留的冒号。四面体必须正定向且非退化。

关节支持fixed、ball、revolute、prismatic、d6。parent可以是world或刚体名称，
child为刚体名称；parent_frame/child_frame为各自局部帧。转动/移动关节接受
轴、固定位置/速度目标、驱动和限位参数；d6当前接受正交的linear_axes和
angular_axes。结构关节刚度/阻尼通过顶层solver中对应rigid_joint_*字段设置。
带多个入边或跨已有rod关节的复杂拓扑需单独验证，不把这份输入接口作为
所有闭环/特殊机构的覆盖证明。mesh刚体、附件、mimic及时间变化的控制脚本
尚未由该JSON入口统一描述；相应官方demo仍使用已有原生demo适配器。

`contact`记录摩擦、法向响应、shape_margin及self_margin/self_gap，均沿用固定
Newton语义。self作用范围与物理半径分别记录；过大的作用范围会在物体尚有
明显间距时施力。`simulation.motion_budget`是数值检测/运动包络，独立于材料。
VBD迭代数不作为这个学习模型的材料输入。

## 已执行的验证与输出

v249用同一未修改832权重实际运行14个短场景，覆盖混合/纯对象、五种关节、
OBJ和静态四面体文件。每项2个原生物理子步、8次共享响应调用，模型全部
张量逐比特保留，完整VBD调用0。初次测试保留了typed过滤表和空粒子记录
两处初始化/记录错误，修正后全组通过。

v250另实际验证box/sphere/capsule、自定义质量/惯量/非零质心、静态刚体，
并拒绝11类非法输入；原生参数与独立体积/质量公式核对通过。真实llvmpipe
窗口推进4步并保存画面，CPU物理步p50约0.591s，不具备实时性能。

新五类资产初始刚体地面间隙最小约6mm；首4步tet主伸长接近1，布料主伸长
约0.99989–1.00044。该场景显式修改了初始布局与接触作用范围，不能把这个
短段与旧受载场景的完整5s误差直接比较，也未证明完整无穿模或形变合理。

每次推理保存实际逐子步`*.npz`、完整静态模型数值`*.asset.npz`和JSON报告；
静态描述独立于任何教师格式。离线几何量测不需要教师文件：

```bash
.venv/bin/python -B scripts/review_native_asset.py \
  --run-report reports/native_assets_v250/window_cpu.json \
  --report /tmp/native_asset_geometry.json
```

量测覆盖地面间隙、体积/伸长和离散时刻的严格横向面穿越；共面/包含、其它
物体对和连续路径仍需补充。未覆盖项明确写入报告，不把零计数当完整证书。
完整证据及实际截图在`reports/native_assets_v249/`与`reports/native_assets_v250/`。

v251已固定a463b73源码，启动同一新资产600步/1s的神经/物理CPU对照，身份与
来源核对见`reports/native_asset_rollout_v251/`。运行中记录不作为完成/质量证明。

v251–v253随后完成上述1s对照，并只修改软体μ、λ各10倍重跑同一冻结权重。
μ=λ=100时，学习版最小局部体积比0.03123；μ=λ=1000时为0.67512，软体
总体积最低值由0.41860变为0.92007。物理控制和显式离线VBD也有相同响应
方向。这是单组参数对照，没有证明所有参数或资产泛化；原低刚度结果保留。
可以显式预览较硬的这一组，不修改默认资产：

```bash
./run-native-asset.sh --device cpu --software-rendering --frames 60 \
  --set objects.1.material.mu=1000 --set objects.1.material.lambda=1000
```

上述CPU版本每1s物理时间约需5分半，不能作为实时演示。完整面–primitive、
不同刚体primitive对及有限包含见证的离线检查见`review_native_asset_pairs.py`；
连续路径、全部包含和共面自接触仍未覆盖。对照图在
`reports/native_asset_material_v253/material_comparison_cpu.png`。

## 从同一资产采集完整历史

`collect_elastic_rod_substeps.py --asset`现在支持当前同时含粒子和原生rod的
JSON组合，用相同资产及参数产生完整原生状态、控制和求解历史。其他纯类型
的JSON输入仍由各自推理适配器处理，这个新数据入口不冒充其全部训练格式。
资产解析后的静态JSON嵌入数据；重建不读取后来可能被编辑的原JSON，mesh
字节和builder实现仍按SHA绑定。旧固定研究场景数据保留原factory验证。

```bash
.venv/bin/python -B scripts/collect_elastic_rod_substeps.py \
  --asset assets/live/native_five_families.json --device cpu --frames 300 \
  --set objects.1.material.mu=1000 --set objects.1.material.lambda=1000 \
  --output /tmp/native_stiff_trace --report /tmp/native_stiff_collection.json
.venv/bin/python -B scripts/prepare_elastic_rod_tape.py \
  --tape /tmp/native_stiff_trace --motion-budget .02 \
  --output /tmp/native_stiff_authored.npz --report /tmp/native_stiff_qualification.json
```

只有实际完整路径检查通过的数据才可继续训练预算检查；采集、加载、CPU反向
均不计训练准入。v254的较硬组完整3000步/5s通过；低刚度组在824号调用
跌破模型0.01局部体积比下限，已拒绝，不能截短或降低下限冒充同一完整课程。
CPU入口在导入设备库前隐藏CUDA，CUDA训练仍需独立占用受控时段并实际证明
12GB预算。新数据尚未加入正在运行的官方课程或冻结的旧混合课程队列。

μ100/λ1000的独立新增条件同样通过完整5s检查，源最小tet体积比0.56152；
它保留较低剪切刚度，只提高体积刚度。两组各七窗口CPU完整反向和驻留Adam
检查均已通过，模型与Adam没有更新。低刚度μ=λ100的80迭代对照仍越过
模型下限并出现一次记录的tet翻转，不能把“多迭代”当成已收敛相容教师。
完整来源、数据SHA和未完成项见`reports/native_asset_training_v254/full_data_readiness.json`。
另两组完整5s独立NN推理已结束并完成采样几何审计，见
`reports/native_asset_quality_v256/completion_verified.json`。两组仍是832/40项
权重，不代表新材料已训练；连续路径、完整包含和实时仍未验收。

## 显式时间步和推理精度实验

已有单组五类场景在h=1/60下完成5s神经推理及采样几何检查，h=1/120的神经
和物理控制也完成5s。h=1/60物理控制在3.4s拒绝，故大步长不是通用稳定性
结论，也不修改默认训练/推理h。可按实际测过的参数观察原生窗口：

```bash
./run-native-asset.sh --device cpu --software-rendering --frames 60 \
  --set objects.1.material.mu=1000 --set objects.1.material.lambda=1000 \
  --set simulation.dt=0.016666666666666666 --set simulation.substeps=1
```

窗口逐步运行模型并渲染1s物理时间，CPU约需24s墙钟、约2.5FPS，**尚未达到
实时速度**。改变h会改变离散阻尼和轨迹；同h独立VBD和失败记录保留在
`reports/native_timestep_v268/`，不能把小h轨迹直接作为同一大h离散方程的真值。

默认`--neural-precision fp32`。可选`bf16`只用于独立推理实验，存储权重和神经
投影输出接口保留FP32，物理步外不得残留autocast；不用于训练。当前CPU实测
BF16比FP32慢约11%，GPU速度仍待独立计时。`solver_step_seconds_total`包含
实际求解及CUDA同步，排除主动限速等待；`seconds`包含整个运行循环及限速，
两者均不含加载启动。无窗口CPU入口在导入设备库前隐藏CUDA，可与训练并行。
