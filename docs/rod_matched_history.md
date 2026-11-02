# Rod 匹配接触历史

v133/v134为原生FREE/ROD场景增加latest和sticky接触历史。共享网络仍为
648维、46,882,811活跃参数。原无跨步接触历史的路径保留，源资产必须明确
开启rigid_contact_history，并提供其原CollisionPipeline的匹配模式和阈值。
不删除原示例的历史开关，不按demo切换独立权重。

## 接受与查询的时间约定

State.history保存上一接受物理调用对应的碰撞缓存，以及上一接受的切向
数值乘子和法向载荷。碰撞缓存的几何时刻为该调用积分前的查询姿态，与
Newton匹配器的save_sorted_state时刻一致，不替换为调用后的物体姿态。

每次新查询，包括拒绝后重试，先从这份接受历史恢复完整匹配缓存，再调用
固定Newton的几何匹配器。scratch不当作物理历史；匹配缓存、接触generation
和乘子只有在物理调用接受后提交。重启使用单一逻辑接触流并显式重新绑定
原生buffer身份；包来自其他buffer或generation时不恢复切向乘子。

| 字段组 | 内容与精度 |
| --- | --- |
| contact_match_* | 排序key、世界中点、法向、count/frame；几何沿用原生float32，key为int64 |
| sticky额外缓存 | 双方局部point/offset，原生float32；匹配后由原几何匹配器重放 |
| contact_query_generation | 上一接受查询的generation，int32 |
| contact_dual / contact_normal | 接受的法向载荷与切向数值乘子，以及单位物理法向，float64 |
| 原rod历史 | rod_dual、Dahl状态、接受COM位姿和初始化标志继续保留 |

latest对上一接受切向乘子作新法向投影、Coulomb锥裁剪和gamma保留；只有
有压缩法向历史、材料和法向支持的匹配行才恢复。sticky通过重放的材料
锚点/C0保存切向记忆，每步切向乘子从零开始。现有有限法向本构固定点
仍解析消去；保存其接受载荷只用于切向恢复门控，不重复加入法向力。

实际接触行全部保留。接受缓存可以只保存有效前缀，至多附一个空占位行；
每次查询前恢复到已声明的完整碰撞容量，补回的仅是未使用的padding。
原生查询仍使用全部候选和原容量上界。batch1接受时整体替换新缓存，拒绝
时保留整份输入历史，不能对两个不同padding形状作逐元素where混合。

材料/过滤在运行中改变时要求重建关联历史。contact_memory.reset只显式
清除接触记忆，保留rod状态；它不是物理瞬移或整场景重置接口。

## 已核对的证据

`reports/rod_matched_v133/kernel_transport_cpu.json`将投影、锥裁剪和保留与
固定Newton的局部warm-start和frame kernel对照；覆盖法向旋转、拉伸/零载荷、
零质量支持/材料/摩擦、新接触、错generation及其他buffer，误差小于2e-6。
仅调用独立局部kernel，没有构造或步进完整VBD。

latest和sticky均在实际584次648维模型的小型承载资产上通过四步原生推进、
2+2重启、超预算拒绝、拒绝后重试的原生状态/缓存逐元素比较，有真实匹配行
和非零切向记忆。原有rod完整残差/正H物理检查也通过。v134进一步用644次
权重验证有效前缀存储，两种模式均通过。见两个版本目录的native与kernel报告。

## 完整原始数据和当前限制

plectoneme的13秒/6240调用和twist_buckling的10.5秒/3780调用均通过原版末态
检查。v134已将完整参考转换为因果输入/历史，并再次检查原末态。源调用t
记录的matching_before其实已经是本次碰撞更新后的缓存；输入历史使用的是
上一接受调用的matching_after与上一接受乘子。双方generation必须对应，
动态姿态/过去乘子连续性和每物理调用一次原始碰撞均逐项检查。

plectoneme源查询最多225行，并有真实承载自接触；buckling原始完整轨迹没有
激活刚体接触，仍有63条rod关系承载。数据分别存225行和一个空占位前缀，
没有删掉实际行。原生候选容量仍分别为6320和4032。原trace没有序列化public
filter-set wrapper，此字段按固定原构造器及相同参数绑定，报告中明确记录，
不声称它是原trace里的逐字节字段。

同一最新644次权重已在两例各三个完整资产窗口通过CPU两步全主干反传。
编码/解码/材料梯度均非零；plectoneme每步18–20条刚体接触实际承载，79条
rod关系承载，buckling为63条rod关系承载。没有进行优化或增加训练覆盖。
数据资格与完整主干报告在`reports/rod_matched_v134/`。

GPU资源检查、加入后续共享课程、完整自主轨迹质量和实时速度尚待验证。
v135已在固定eed63c2工作区用644次权重启动buckling的原始630帧/10.5秒CPU
自主推理，要求原末态检查；这是尚在进行的完整任务尝试，不是通过记录。
启动身份和源码在`reports/rod_matched_v135/native_launch.json`。同期GPU继续
v129训练，CPU计时不作公平加速比较。主入口现也支持`--gpu-memory-gib 12`，
后续CUDA推理使用同样Torch10GiB加原生2GiB的预算；本轮尚未运行CUDA杆推理。
pile的4000段容量/资源、滑台的有限关节与rod混合装配、RJ45的网格/SDF与
后处理仍有独立缺口。本模块没有补齐这些项目，也不支持外部求解器耦合。
