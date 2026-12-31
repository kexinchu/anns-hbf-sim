# Example · GPU + HBF 向量检索的历史优化对照

**以下数字保留原实验的快速模型口径。** [模型分类与复现](../../examples/anns-fast/README.md)说明各项数据可用于哪些判断。正式 HBF 时序见 [E036](../../experiments/E036_detailed-hbf-p0/README.md)。旧的吞吐增幅和方案排名尚未在详细模型重新验证。

**优先保留单副本共访布局、跨批预取、共享页槽、GPU 发页、连续范围回传和并行分段。** 前三项解决容量、访问局部性和并发问题。后三项在同一组 30M 查询上把吞吐从 23,907 提到 34,942 QPS，累计提高 46.16%。节省的流水线周期中约 87% 来自 GPU 发页。

[实验目录与决策](../../PROJECT.md) · [各项原始对照行](../../experiments/E027_bandwidth-accounting/analysis/effects.csv) · [历史方法索引](../../experiments/E027_bandwidth-accounting/analysis/methods.md) · [双页缓存与反馈](../../experiments/E028_bank-feedback/README.md)

后续 E030 固定上述 34,942 QPS 默认配置，进一步优化 GPU 读请求的生成。索引融合在 RTX 4060 上把建表从 467.0 降至 313.2 µs/批，H200 + HBF 确认轮为 35,237 QPS（+0.84%）、1,198.2 GB/s，P99 为 4.730 ms。页请求数相同，额外的列表字索引为 218.85 MiB。[实现、对照与适用范围](../../experiments/E030_spann-fused-submit/README.md)

E031 将静态索引版按有序页前缀发布。允许评分准备前发令后，整批对照为 35,281.07 QPS；262,144 页一段为 35,295.09 QPS，P99 4.69375 → 4.65961 ms。完整每臂 80,870,579 个 FP32 候选距离一致。该约 0.04% 吞吐增益来自固定 W2 模型。[分段与争用实验证据](../../experiments/E031_spann-segment-submit/README.md)

## 先看能够直接叠加的三项

LAION 30M，SPANN p35 单份完整向量，GPU 显存预算 7 GiB，每批 64 查、同时在途两批。1,024 条查询各跑两遍，冻结路由和有序 Top-10，Recall@10 为 95.0684%。RTX 4060 Laptop 实测 GPU 开销，投影到 H200 + HBF 事件模型。每遍平均延迟均小于 10 ms，计时从准入到完成，不含凑批和外部排队。

| 逐步加入的改动 | QPS | 上一步至本步 | 有效 GB/s | 每批净省 | 原因 |
|---|---:|---:|---:|---:|---|
| 旧前端，整页回传 | 23,907 | — | 812.9 | — | 已有物理页合并、单份布局和共享池 |
| [路由后由 GPU 整理并发布读请求](../../experiments/E021_software-feed/analysis/anchors.csv) | 32,920 | +37.70% | 1,119.4 | 733.0 µs | 省去头部结果回传、主机排序与多次同步。HBF 有请求的时间占比从 65.65% 升到 90.28% |
| [只回传页内首末有效行之间的范围](../../experiments/E021_software-feed/README.md) | 34,462 | +4.68% | 1,171.8 | 87.0 µs | 62.287 → 34.630 MB/查，接收写入与精排读取争用下降。每页仍需感测一次 |
| [并行查找列表分段边界](../../experiments/E022_fused-pairs/analysis/sweep.csv) | **34,942** | **+1.39%** | **1,188.2** | **25.5 µs** | 多列表独立二分并做前缀和，准备从 85.56 降到 36.03 µs/批 |

默认方案占 5.191 GiB，平均延迟 3.571 ms。GPU 发页指路由后的请求生成与发布，真实硬件门铃、执行及通知未经实物验证。详见[逐步计时](../../experiments/E027_bandwidth-accounting/analysis/sequence.csv)和[新旧代码路径](../../experiments/E027_bandwidth-accounting/analysis/research_questions.md)。若只支持整页传输，配合并行分段为 33,456 QPS、1,137.6 GB/s。

## 有效果，但要说清改善的目标和适用范围

下表各行用各自原实验的基线，不能相乘或相加。

| 尝试 | 实验观察 | 使用条件 |
|---|---|---|
| [按全部所属列表重排向量](../../experiments/E004_single-copy-layout/README.md) | B4 每查询 34,534 → 16,573 页，少 52.0% | 共访行放在同一物理页，减少读放大 |
| [单份向量和部分复制](../../experiments/E011_gpu-delivery/analysis/service.csv) | HBF 向量区 78.86 → 28.61 GiB，省 63.72%。含本机收发代理，B4 吞吐 1,671 → 1,406 QPS。额外复制 20% 恢复到 1,525 | 单份节省容量，部分复制以空间换取更紧凑的页面 |
| [跨批预取](../../experiments/E017_accelerator-scaling/README.md) | B44，W1 → W2 同轮 +40.93%，平均响应多 1.410 ms | 用另一批已知请求隐藏等待。后续批数继续增加会抬高延迟 |
| [共享缓冲池和流式精排](../../experiments/E018_streaming-slots/README.md) | B64/W2 整批独占需 8.961 GiB，共享降到 5.040 GiB。再拆为两段，22,706 → 25,106 QPS，+10.57% | 先消费就绪段，提前回收槽位。B48 同项 −1.26% |
| [取消段间排空](../../experiments/E019_continuous-feed/README.md) | B64 同为分段消费，+0.54% | 滚动补位缩短空窗，提升较小 |
| [列表归属去重](../../experiments/E022_fused-pairs/analysis/vs_parallel.csv) | 少算 11.62% 的查询与向量对，35,165 QPS，较默认 +0.64%。固定忙时 HBM 流量下界后 −0.26% | 物理页已去重，命中缓存的重复运算可能本来就便宜。保留为可选项 |
| [自适应列表预算](../../experiments/E007_tuned-online/README.md) | B4 同召回 95.215% 下对 44 头上限 +4.43%。对调优后的 40 头主对照仅 +1.76% | 收益依赖参照和搜索预算。与默认固定 p35 分开 |

## 为什么下面的方案没有成为默认

| 尝试 | 计费后结果 | 限制 |
|---|---:|---|
| [增加在途批](../../experiments/E021_software-feed/README.md) | W2 → W3 仅 +0.74%，均值 3.660 → 5.318 ms | 大部分等待已隐藏，W4 吞吐回落 |
| [按 bank 轮转](../../experiments/E021_software-feed/results/bank-replay-001/raw/bank.csv) | 免费重排 +1.91%，付费 −1.24% | 重排要 65.5 µs/批，超过少等的时间 |
| [页面一到就逐页精排](../../experiments/E019_continuous-feed/analysis/same_pool.csv) | 同池 −6.93% | 等待减少 17.9 µs，分派等开销和 HBM 争用分别增加约 103、105 µs |
| [逐行原子去重](../../experiments/E022_fused-pairs/README.md) | 两轮相对旧控制分别 −2.30%、−2.32% | 全量建立查询归属的费用超过省下的距离计算 |
| [投影下界与阈值反馈](../../experiments/E023_page-prune/README.md) | 少读 2.31% 页，QPS −21.15% | 等更紧的阈值推迟发页，判断有计算成本 |
| [重排后按块剪枝](../../experiments/E024_block-layout/README.md) | 最快 64 页块 −1.74% | 一个未排除向量就可能保留整块 |
| [物理页共享四行码](../../experiments/E025_shared-page/README.md) | 普通查询只省 0.2223% 页，全量 QPS −21.04% | 跨查询共享机会有限，仍需判断每条归属 |
| [路由阶段按需判断](../../experiments/E026_route-gate/README.md) | 普通记录 95.11% 绕过判断，投影仅少读 0.03632% 页 | 仍触发 30/32 批，初始第十名阈值较宽。只测工作量，未测端到端增幅 |
| [双页缓存与 64 B 前缀反馈](../../experiments/E028_bank-feedback/README.md) | 35 点中 28 个达标。最快 25,812 QPS、825.5 GB/s，较一次连续范围分别 −26.13%、−30.52% | 512 B 可少传 40.16%，但全量判断仍要遍历 512 维。最快点补读只有 1.42% 免去重复感测 |

**双页缓存的诊断。** [相同工作量下](../../experiments/E028_bank-feedback/analysis/tables.md)，即使把最快点的补读全部设为命中，仍只有 25,753 QPS。判断、压实和发布需 1,571.7 µs/批，超过精排节省的 724.6 µs。保留一次范围回传。若下一版能在路由阶段筛出少数值得分段的页，应先检查这部分判断预算。

## 读表时的三个边界

- 有效带宽按批内不同向量实际需要的字节算，链路字节还包含连续范围中的空洞。减少传输量有时会同时降低 GB/s 和增加 QPS，需分开判断。HBF 的 3,072 GB/s 是配置的链路上限。
- [早期 IVF–RaBitQ](../../experiments/E027_bandwidth-accounting/analysis/retrospective.md) 的 1M 实机候选测试中，缓存设备属性把 B1 的 1.198 ms 降到 0.277 ms，B128 打包解码加 INT8 DP4A 比原始 FP32 候选快 36.94%。候选阶段、不同规模及不同介质模型的数字不并入本表。
- [介质理想供页](../../experiments/E012_bandwidth-prefetch/README.md)、[绕过 HBM 的设想](../../experiments/E020_return-path/README.md)和[2 TB/s 条件推导](../../experiments/E027_bandwidth-accounting/README.md)用于定位瓶颈。测得某一步更快、理想队列带宽更高，都不能代替同答案的端到端对照。


## IVF–RaBitQ 上的同轮发页对照

LAION 30M，IVF p350，B4/W1，两遍各 1,024 查，四种发页路径的有序结果相同，Recall@10 95.3027%。在同一端点、相同页序下，NumPy 主机、预分配 C++ 主机、GPU 整页分别为 904.42、984.81、1,008.38 QPS。GPU 相对 C++ 平均省 94.95 µs/批，QPS 提高 2.39%。在 RTX 4060 Laptop 软件时间加模拟 HBF 等待的口径下，初筛占 68.62%，介质等待占 2.60%。逐页连续区间回传少传 82.62% 的字节，吞吐为 999.69 QPS。该对照使用 IVF 的两个串行页请求阶段，与 SPANN 的 B64/W2 供页结果分别计量。[E029 实现与判断](../../experiments/E029_ivf-device-pages/README.md) · [配对结果与 9 点扫描](../../experiments/E029_ivf-device-pages/analysis/tables.md)
