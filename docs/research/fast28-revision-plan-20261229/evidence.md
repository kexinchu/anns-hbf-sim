# 补充材料如何进入论文

[返回修改计划](README.md) · [作者原笔记](../../../paper/README.md#补充信息)

按当前主稿、作者笔记、实验 README 与已列出的文献区分证据用途。这里只核对写作依据和算术，没有重查运行日志或复测。下文的 **2b70** 指[另一工作树](../../../paper/evidence.md#L7)，与主检出存在同号实验。

## 先解释带宽的四种口径

用一页四条向量举例。假设页缓冲未命中，只有一条 1 KiB 向量需要评分。整页读和只取这一条都会触发一次 4 KiB 页感测，回传量分别为 4 KiB 与 1 KiB，评分量仍是 1 KiB。把常被一起选中的向量放在同一页，才有机会进一步减少要感测的页数。

| 要判断什么 | 使用哪个量 | 不可据此推出 |
|---|---|---|
| 模型允许多快 | 每通道能力、通道数和 GPU 接收上限 | 实际运行已达到峰值 |
| 何时有数据返回 | 至少一条通道在回传的时间占总时间的比例 | 所有通道的平均忙碌率或存在未完成请求的时间占比 |
| 实际搬了多少 | 物理回传字节除以总时间 | 这些字节都参与了评分 |
| 有多少不同向量参与评分 | 表 2 的有效带宽，每批按向量 ID 去重的评分字节数除以全程时间，分子跨批累加 | 搜索代价相同或 QPS 相同。还要看同口径下每问分摊的评分字节 |

[补充第 115–160、215–217 行](../../../paper/README.md#L115)中的算例可留作内部推导。[OCP v0.7.0 §4.1](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=15)支持 16 个独立主机通道、4 KiB 页与页内 64 B 粒度的对齐读取。正文以[实验模型](../../../experiments/E057_tuned-recall/README.md#L21)标明速率。规范中的目标带宽用 TiB/s 表示，下面按笔记的十进制单位计算。

- 若假设协议效率为 75%，原始 256 GB/s 每通道折为 192 GB/s，16 条合计 3.072 TB/s。表 2 另设 GPU 总接收上限 3 TB/s。4 KiB 在 192 GB/s 下需 21.33 ns。笔记的 16 ns 和 1,250 对应原始线速，不能用于上述有效速率。每页字节数乘并行单元数的量纲仍是字节。
- 按稳定整页回传估算，只取感测这一段，3 TB/s × 20 µs = 60 MB，折合平均约 14,648 个 4 KiB 页，2 µs 则约 1,465 页。2,048 个这样的页只有 8 MiB。平均并行页数、物理 bank 数和批宽没有一一对应关系。仅凭这个估算不能断言某批宽违反尾延迟要求。
- [2,648 GB/s](../../../experiments/E012_bandwidth-prefetch/README.md#L80)来自预知全部地址并移除 GPU 与槽位限制的人工供页。[1,365 GB/s](../../../experiments/E027_bandwidth-accounting/README.md#L95)来自固定页序的连续范围回传。两者都不能充当所有布局的硬件上限。不要把每 bank 两页、全局缓存配置或固定感测时延写成通用要求。

## 三张表分别回答什么

| 主稿取值 | 补充材料差异及处置 |
|---|---|
| [表 1](../../../paper/tables/storage.tex#L19) · RTX 4060 Laptop、7 GiB、两次泊松到达试验，完成率和平均响应时间 | [笔记第 162–175 行](../../../paper/README.md#L162)保留作历史记录。10M HBF 用 5,888 / 9.60 ms，30M 用 720 / 9.11 ms。30M NVMe 为 No pass。见[两轮取值说明](../fast28-table1-20261228/README.md#L7)。原向量单独装得下主存，连同剩余索引才超限。 |
| [图 1 和表 2](../../../paper/sections/motivation.tex#L15) · H200 级单批模拟、2 µs、关刷新、查询间不合并，按查询数加权的平均批服务时间 ≤10 ms | [笔记第 219–245 行](../../../paper/README.md#L219)混有旧选点。按 [E057](../../../experiments/E057_tuned-recall/README.md#L47)，BANG 固定 160，其余方法分别调批。SPANN 34 头恰达 95%，26,706 QPS、836.03 GB/s、41.23%。35 头的 26,191、837.34、41.41% 另有条件。避免概括为“所有方法不足 1%”。 |
| [表 3](../../../paper/sections/motivation.tex#L108) · [E033](../../../experiments/E033_spann-refresh/README.md#L13) 独立 SPANN，35 头，每批 64，最多两批，20 µs，按每块一百万次前台感测触发 | 保留关闭、1、2、4 ms。延迟从准入计至返回。52.6 ms 是[压力档](../../../experiments/E033_spann-refresh/README.md#L67)。[FLINT §3.2](https://arxiv.org/pdf/2608.25062#page=6) 的 54.2 ms 按 1,024 次编程及一次擦除计算。不能用它或 NVMe 的延迟解释表 3 的设定。 |

**评估要补的对照说明。** [当前图](../../../paper/figures/recall-qps/README.md#L30)展示五种适配。E057 还记录了 CAGRA-style 的 34,963 模拟 QPS，GPU 费用含[合成微基准估计](../../../experiments/E057_tuned-recall/README.md#L63)。保留图中五种方法的观察，评估时需交代第六种适配的可比范围，避免宣称 SPANN 在全部方法中最快。第 195–212 行约 98% 召回的图与 IVF 对照缺少对应实验条件，暂不引入。

## 应优先选哪些设计证据

| 材料 | 可以解释的现象 | 使用限制 |
|---|---|---|
| [第 247–294 行](../../../paper/README.md#L247) · 批量与空间 | [E018](../../../experiments/E018_streaming-slots/README.md#L60) 中每批 64、两批在途，整批预留 8.961 GiB，流式共享 5.063 GiB。 | 前者超出 7 GiB，不能当可行基线。共享接收区和缓存命中分开解释。[41.52%](../../../experiments/E050_serial-sharing/README.md#L55) 是批宽 160 单批合并页，[47.75%](../../../experiments/E047_h200-comparison/README.md#L47) 是批宽 80 两批。不可串接成批宽 44 的结果。 |
| [第 295–304 行](../../../paper/README.md#L295) · 选择性回传 | [E021](../../../experiments/E021_software-feed/README.md#L63) 的同轮对照为 32,920 → 34,462 QPS。[E027](../../../experiments/E027_bandwidth-accounting/README.md#L49) 说明每问回传 62.287 → 34.630 MB，感测数相同。 | 用于说明传得更少也能更快。与后续整页路径分开。 |
| [第 305–317 行](../../../paper/README.md#L305) · 页面布局 | 区分副本容量、每感测页参与评分的字节与回传载荷比例。15,207 和 11,289 均按查询分摊，后者为 [11,559,448 页](../../../experiments/E049_original-serial/README.md#L83) 除以 1,024。 | [38,439](../../../experiments/E038_anns-sg3-replay/README.md#L29) 是旧 20 µs 模型第二遍。[38,955、1,741.31 GB/s、73.32%](../../../experiments/E049_original-serial/README.md#L93) 才是同一组 2 µs 结果。不同索引及路由下的差值不能全归布局。 |
| [第 318–331 行](../../../paper/README.md#L318) · 流水和回收 | **优先画这组三点。** [E039](../../../experiments/E039_gpu-ftl-sg3/README.md#L132) 固定页流和 GPU 计价，单活动组 25,520、批内双槽 27,872、再允许跨批 38,955 模拟 QPS。 | [等槽时间](../../../paper/evidence.md#L26)占总时间 21.69%，可能和 GPU 工作重叠。不能与争用占比相加。只读 [E054](../../../experiments/E054_subslots/README.md#L11) 的 43,205 相对 [E053](../../../experiments/E053_slot-flow/README.md#L7) 同口径 43,040 只高 0.38%。[主树 E062](../../../experiments/E062_fine-prefetch/README.md#L54) 的 64 MiB 动态预取为 41,020，低于 1 GiB 对照。 |

## 读刷新只承担一个系统问题

**一组候选只差一页时，能否及时拿到这页，同时按要求完成刷新？** [OCP §11.5](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/#page=118) 限制同一裸片上的同时发令。整块连续禁读是模拟选择。页命令之间安排前台读也不等于打断正在执行的编程。

- [笔记第 418–473 行](../../../paper/README.md#L418)同时出现异址与原址。先标清取数路径。按 [2b70/E062](../../../../.codex/worktrees/2b70/anns-hbf-sim/experiments/E062_spann-refresh/README.md#L7)，4.844 µs 来自 E051 的单块迁出读直接交付，不能代替查询延迟或全块完成时间。
- [旧稀疏 R128](../../../paper/refresh.md#L31) 的 61,976 → 75,101 是含回收的模拟 QPS，同时改变需求排序与逐页放行。批 P99.9 与表 3 的查询 P99 分开。考虑[历史计时更正](../../../paper/refresh.md#L7)，不用它证明密集 SPANN 的刷新收益。
- [2b70/E063 密集 SPANN](../../../../.codex/worktrees/2b70/anns-hbf-sim/experiments/E063_spann-forward/README.md#L59) 在同一原址回写模型下计入全部排空。百万阈值，写后重读 3,890、普通迁移读直接交付 11,597、再加检索预告 11,579 模拟 QPS。十万阈值分别为 2,134、7,481、7,634。32 批的 P99.9 只是最大值。应保留普通直接交付作对照，预告的额外收益尚不稳定。
- [第 476–483 行](../../../paper/README.md#L476)的文献是 [HAVEN](https://arxiv.org/abs/2603.01175)，[§3.1 已引用](../../../paper/sections/motivation.tex#L38)。从原始向量是留在存储侧还是回到 HBM、距离由谁计算解释区别。与 [FLINT](https://arxiv.org/pdf/2608.25062) 和 [HBFresh](https://arxiv.org/pdf/2611.36929) 对照时说明应用、硬件支持与维护粒度，避免把主机管理或按页刷新本身宣称为首创。
