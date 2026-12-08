# 三组残余的真实 trace 验证

2026-11-23。**没有得到三个通过最强兼容基线的完整反例。得到的是：A/D 当前固定候选路径的重复读论点可以排除；B/C 的缓存重复读在较大等预算缓存下几乎消失，但搜索信息依赖尚未完成最强算法比较；E/F/H/G 已补出原生维护 trace，却仍缺少证明重复搬运/隔离残余的关键事件。** 不进入 FTL/controller 设计。

本轮完成了实际 CPU 回放、原生动态索引执行和独立复核。没有执行新的 GPU 性能测试、物理 HBF 测试或未校准 HBF 时间模型。以下“读取”若未另行说明，指指定策略下的逻辑页请求核算；不是物理 NAND sense 测量。

## 1. A/D：完整页 drain 并不要求缓存所有完整页

使用此前 GPU 原生 BIGANN1B 路径捕获的 1,024 条 query（qid 2000–3023），每条最终候选 20,000，记录为 4B ID＋128B uint8 vector。恢复了原始候选位置、文件 namespace、真实页地址、页内偏移，以及同一批候选经 O_DIRECT 导出的真实字节。不是 ID×record-size 的猜测布局，也不是 q1793/q111 的历史两条模型样例。

源码确认 final top-R 与全部 page/sector demand 在 raw I/O 前已知；raw distance 结果不会产生下一批候选。比较两个普通策略：

1. 按页合并，完整 drain 到一个 4KiB staging buffer，立即将所需 132B 记录片段拷入最终紧凑数组，然后释放 staging。跨页记录分别写入同一最终记录的对应字节。
2. 将所有已知 sector 按页合并，在离开该页前读完所需 sector，直接组装相同紧凑记录。不要求驻留租约、未来需求预测或新的 FTL 接口。

二者均执行 C++ 数据搬运，再核对全部候选字节及整数 squared-L2/top-10；distance/ID tie-breaking 与原始输出一致。未请求的页内字节填零，故这是捕获数据的 assembly/correctness replay，不是重新测量完整物理页读。

| 指标 | 完整页 drain＋压紧 | 已知 sector 按页合并＋压紧 |
|---|---:|---:|
| 通过完整字节及 top-10 核验 | 1,024/1,024 | 1,024/1,024 |
| 总逻辑页访问 | 10,553,689 | 10,553,689 |
| 同一 query 内重复页访问 | 0 | 0 |
| 地址传输覆盖总量 | 43,227,910,144 B | 3,807,699,904 B |
| 每 query 增量工作空间账本 | 3,509,632 B | 3,825,600 B |
| 双方统一增量预算 | 3,840,000 B | 3,840,000 B |

预算计入最终 compact records、额外 uint64 start-address 数组、fragment 排序数组的实际 reserved capacity、接收 staging 和 64KiB 控制/栈预留。原有 descriptors、producer、scorer、allocator 等属于共同费用，不是免费内存。这个账本是有界实现构造，**不是进程 RSS 或真实硬件 SRAM 峰值测量**；Python 审计和输入 fixture 的内存不算作该部署工作空间。两个策略互为替代，不同时占用两份预算。紧凑输出本身保存了所有之后仍需要的记录，因此不需要保留数十 MB 的完整页缓存。

一个完整可复现的具体样例为 rid=0/qid=2000：20,000 records、9,532 页、58,418 sectors。全部候选字节和原输出一致，普通完整页与 sector 路径都只访问各页一次。完整原始 NPZ 保存在 `inputs/native_demands/request_0_demands.npz`，逐 query 校验和 hash 位于 [paired accounting](results/ad/accounting-v2.json)。这构成对“必须扩大驻留/租约才能避免重读”的**反证**，而不是支持该机制的正例。

完整页比 sector 地址覆盖多 11.3528 倍，但不能据此制造新的 baseline 缺陷：第二个普通策略同时保持单次逻辑页访问与小传输量。新增 controller 必须证明这个普通组合没有的收益。两条路径都没有验证真实 bank 间干扰、sense 次数或传输完成时间；完整页顺序 drain 的可行性也不等于它在高并发下最快。

**裁决：排除这批固定 final-R 查询上的同-query 重复读取/延迟消费驻留残余。** 不把结论扩大到真正多轮精化、跨 query 调度、物理 bank 干扰或全部 A/D 场景。没有得到吞吐或 p99 改善证据。

## 2. B/C：重复读可以消除，信息依赖没有因此被证明不可消除

使用真实 SIFT1M HNSW 的 1,024 条完整查询、68,193 个因果波次；保留当时已评分的 queue、合法 top-8 prediction、parent、demand、answers。分别使用已有 Gorder/Porder 布局，输入全部冻结 hash。不与上一组 BIGANN 查询或维护查询拼接。

执行原始顺序、wave 内页合并、LRU、64/128 页 eager top-8 lookahead 等控制；每个 speculative read 和无用 eviction 均计费。双方总预算相同，包括 staging；更强普通控制直接在替换槽接收，从而允许全部预算保存页内容。独立审查还修正了离线 OPT 必须允许 bypass 的问题。下表为普通 Gorder wave 合并＋LRU、使用全部物理页槽的结果。

| 总页存储预算 | 普通实际回放请求数/query | 固定序列的乐观 OPT 请求数/query |
|---|---:|---:|
| 4 KiB | 913.9746 | 890.9590 |
| 68 KiB | 894.8389 | 792.4590 |
| 260 KiB | 851.2451 | 720.3994 |
| 1,028 KiB | 765.4961 | 702.3545 |
| 4,100 KiB | 702.4033 | 702.3545 |

这些是**真实 trace 上执行计数得到的请求数**，不是新的原生搜索读 IOPS 或时延。OPT 使用未来信息且固定 wave 内顺序；total-slot OPT 还允许理想 bypass，是乐观松弛，不是可部署算法，也不是所有合法重排的全局最优证明。相同高预算下，Porder 普通策略距离 compulsory/OPT 也仅约 0.0410 页/query。Gorder 的差额为 0.0488 页/query；在该范围内，没有显著的重复读字节空间可交给新缓存机制。

确实保存了一个完整信息释放样例：**qid=3338，wave 2→3**，下一 parent=58591，不在原 top-8 中。即使假设此前全部 demand 和 top-8 prediction 页已经免费读入并永久保存，下一波仍有 Gorder 19 页、Porder 15 页不在这个集合中。[witnesses.json](results/bc/bc-output-v1/witnesses.json) 保留完整 query，而不是只保留三步片段。

这个样例证明有限 top-8 预测不能提前覆盖全部需求，**不证明已有算法无法处理**。原图邻接已 resident，缺的可能是决定后续 parent 的距离/排序信息；full-frontier 获取、resident codes、AiSAQ 信息布局、page-mate scoring、PipeANN 异步推进都可能改变需求和控制流，不能只在冻结 trace 上重排来完成它们的比较。eager lookahead 也不是异步 outstanding-window 调度的时间模型。

**裁决：在该缓存预算下排除“还有大幅重复页读取可省”的论点；信息依赖只保留为诊断样例，未通过最强兼容基线。** B 的少筛选/规则扫描与 C 的不同搜索推进策略仍需同质量闭环比较。这批 SIFT1M 数据本身可驻留 GPU，也不能充当 out-of-HBM 部署证明。没有有效物理 bank 映射或校准时间，不能宣布 sense、bank 倾斜或 GPU 依赖已被确认是吞吐瓶颈。

## 3. E/F/H/G：已得到真实操作 trace，尚无完整重复搬运反例

实际执行了官方 AsterVec 0.2.2 原生引擎：真实 SIFT 初始 20k vectors，64 insert、32 delete、32 replacement，期间 224 次查询，共 720 条顺序事件与 128 次 mutation acknowledgment。这是确定性构造 workload 上的真实执行，不声称是生产到达记录。

每个 query 对其当前 active set 重算 exact ground truth。平均 recall@10 为 0.992857；无返回 inactive/deleted ID。独立 reviewer 进一步核对完整输入、导出数据逐值一致性、操作 begin/ack 配对、状态版本、脚本/原始 trace hash 和全部 224 个 FP64 真值结果，均通过。

但这只是小规模串行 native correctness/instrumentation control：没有多轮清理稳态、有限 reserve 压力或并发隔离。文件大小、tombstone 计数和 `/proc/self/io` 不能定位同一 record/version 是否先由索引维护搬运、又由物理回收搬运；当前 wheel 未给出这样的 copy-identity trace。不能把这些聚合 counters 翻译成 NAND 写放大。

原 LSM-Vec benchmark 固定的引擎 submodule 当前 fetch 返回 `Repository not found`；可运行的 AsterVec 是单独注明的后继引擎控制，不冒充论文固定版本复现。OdinANN artifact 已取回审查但未执行比较。最强动态维护、生命周期放置、镜像和公平调度组合**没有完成比较**。

**裁决：E/F/H/G 未证实，也不能排除。** 原生操作捕获从“没有数据”推进到可独立审计，但并未找到足以支持新 allocator、FTL 或 controller 的反例。下一份必要证据是同一 record/version/content hash 的完整 copy/retire 关联，随后才能比较普通协调维护；H/G 还需要实际副本生命周期/多租户执行，当前串行查询不能替代。

## 本轮停止边界

| 问题 | 本轮处置 |
|---|---|
| 固定 final-R 因 bank buffer 生命周期而必须重复读取 | 当前真实查询路径排除；普通 drain/合并已提供反证 |
| HNSW 在约 4 MiB cache 下还有显著重复读空间 | 当前 trace 的字节目标排除；不推导 latency 上界 |
| 更强搜索信息组织能否改变 bytes/dependency/parallelism 前沿 | 未完成最强闭环比较，不能宣称成立或不存在 |
| 原生维护是否重复搬运、热点复制/隔离是否有新矛盾 | 缺关键事件及匹配对照，未通过 gate |
| 是否推进新 FTL/controller | 不推进；没有一个已通过的完整正例 |

当前 `anns-hbf-sim/docs/ACCEPTANCE.md` 仍明确 `performance_ready=false`。因此本轮没有把计数乘以某个假设 sense latency 来生成显著性能收益。原始 trace、输入 hash、脚本、逐 query 结果、完整 witness、native 数据库和独立审核均保留；复现入口见 [REPRODUCE.md](REPRODUCE.md)，细节见 [A/D 审核](AD_AUDIT.md)、[B/C 证据](BC_EVIDENCE.md)、[维护证据](MAINTENANCE_EVIDENCE.md)及[独立维护审核](MAINTENANCE_REVIEW.md)。
