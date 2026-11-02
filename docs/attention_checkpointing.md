# 注意力块的内层重算

v188在关系FFN分块后已越过原显存溢出位置，但外层编码器反向重算继续
保留各注意力块的中间值，在注意力FFN末端触及Torch10GiB上限。异常时
待分配12MiB，Torch已分配约9.91GiB、保留未用93.03MiB。

可选`checkpoint_attention_blocks=True`将6层编码和4层解码的纯注意力
块分别置于非重入checkpoint中。计算公式、头数、宽度、token、关系、
输入参数和原物理检查不变；启用主机编码器输入时，各块输入也暂存在
CPU。query/context/sizes在初次计算前统一连续布局，保留重算元数据检查。
默认关闭，不改变既有checkpoint的state键或添加参数。

`reports/attention_checkpoint_v189/`包含CPU/CUDA各16组对照：32/648维、
共享/交叉query-context、非连续batch输入、外层checkpoint和主机输入。
全部输出与输入/参数梯度通过检查，保留实际舍入误差；同时核对两种资源
配置严格载入832次的全部模型state，仍为46882811个共享参数、6+4层。

训练入口已支持该选项及正整数`checkpoint_relation_ffn_rows`迁移，必须
与课程声明的资源策略完全匹配。不匹配或无效策略在Torch/Warp/CUDA
初始化前拒绝。资源键未加入物理比较策略白名单，全部原开发与更新前
检查仍然要求通过。此改动本身不准备新课程、不增加训练准入或优化次数。

算子对照和配置检查不能代替完整滚轴的CUDA反传、12GiB资源、完整原生
效果或实时验收。资源用法为研究入口中的显式
`--checkpoint-relation-ffn-rows 8192 --checkpoint-attention-blocks`。
