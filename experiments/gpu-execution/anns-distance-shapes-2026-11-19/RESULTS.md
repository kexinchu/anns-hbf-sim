# 真实 ANNS trace：padding、tile、配对与复用

当前结论：不能把“共享候选 + grouped GEMM”作为 HBF 设计的前提。固定候选精排与完整 IVF 列表扫描处于不同区间；API-level padding、内部 tile 空槽、非候选配对和实际 kernel 时间必须分开。主实验、精确INT8补强与匹配缓存操作的全trace确认均已完成；结果的独立审核记录与原始证据一并保留。

## 工作负载与测量边界

- **BIGANN 原生 GPU PQ 候选 trace**：1,024 个真实查询，每条 20,000 个候选，原始 uint8、D128、精确 L2。候选从原实际 O_DIRECT 记录导出，真实 ID、query、向量和旧 top10 一并冻结。全部导出经过 CPU 全候选精排核对，另有 16,384 次原始 base 记录核对和转移后 SHA 核对。性能确认使用 rows128:1024，共896条；调参查询与其分离。
- **T2I10M 完整列表扫描**：2,048 个 held-out 查询，真实 GPU coarse routing，IVF4096、nprobe256、D200、FP32、TF32 禁用。它不是 PQ-filtered rerank 的代用工作负载。完整 raw-list 扫描会暴露远多于精排的重用机会。
- 同一 A6000 GPU1 顺序执行，无其它 compute process；CuPy pool 限制32GiB，记录实际端点内存。该限制不等于对所有库瞬时分配的连续峰值证明。GPU/index residency、offline index packing、各阶段计时边界均单列。
- BIGANN 的全确认 GPU 表计入 uint8 layout/conversion、distance 和完整 top10，排除 H2D/D2H、CPU staging、候选生成、存储及批等待。每次重放前在图外触碰32MiB GPU buffer；这是缓存扰动，不是已证明的冷缓存状态。计时事件节点位于 CUDA graph 内。
- T2I 主表为 CPU query 到 CPU top10 的普通 wall，索引已在 GPU；包括真实 routing、GPU grouping、必要 host metadata 和结果返回。各批已形成，未评估到达流及等待组批的 SLO。

## 四类开销的实际证据

### 1. 显式 padding

BIGANN 所有 query 均 R=20,000、D=128，候选长度的 global-max padding 为零。专用核的尾 tile 容量浪费很小，且越界候选在距离计算前受 guard；排序槽位与实际距离运算不能混为一谈。

T2I 的强分桶 SGEMM 按 query-count 的2次幂和 list-size 的512倍数分桶。B128 的 API 矩阵位置为有效配对的 **1.5045倍**，B1024 为 **1.5967倍**。真实 exact grouped API 的形状完全按组设置，此项为 **1倍**。fused16/B128 的 M×N×K 容量为有效工作的 **2.4138倍**；fused32/B1024 为 **1.3427倍**，已包括 D200→208 的 K tile 尾部。

### 2. 内部 tile 几何

CUPTI 实际记录表明，profiled T2I/B1024 与 BIGANN/B128 FP32 grouped 均选择 `cutlass_80_simt_sgemm_grouped_128x128_8x4_align1`。根据官方 CUTLASS generator 的命名约定，这是 M128×N128×K8、4 stages 的解释；内部 cuBLAS 生成源码不可见，因此保留这一来源边界。

| 实际 profile 条件 | API 矩阵 padding | 有用配对 / 内部 tile 几何容量 |
|---|---:|---:|
|T2I，B1024，首个真实 batch|0|42.3041%|
|BIGANN，B128，每组 M20000×N1|0|0.777518%|
|BIGANN，FP16 batched，按实际WMMA kernel名解释的16×16 tile|0|6.25%|

这些是根据实际选中 kernel 和真实形状计算的**几何比例**，不是 SM/Tensor Core 利用率，也不是已执行 FMA 指令数。FP16同样沿用上述命名约定解释、内部生成源码不可见的边界。persistent CTA 数量不能当作逻辑 tile 数。未对缺少可靠命名约定的其它私有 cuBLAS kernel 解释 tile。

### 3. 额外配对计算

对 BIGANN/B128，把每批候选并集交给所有 query 的 dense-union 方案，有用配对比例只有 **0.7825%**，约127.8倍 API 配对。实现仍必须恢复每条 query 原本的 membership，再做 top10；非候选结果没有进入输出。

这一控制也实际运行了：GPU unique、union gather、FP16/FP32 GEMM、原候选选择全部计入普通路径。在固定 metadata 的 GPU graph 中，B128 为 **6.593 ms/批**，包含 gather/conversion、全部 dense pairs 与精排，但不含 unique/H2D。该数来自 row128 开始的首个128-query批次、5次重放；同一批次原 `bigann-main-v2` 的 fuseddp256 重放为 **0.808ms**，两者均没有额外32MiB触碰。它不是“算术多128倍，所以必慢128倍”的推测，也不是把单批结果冒充全896条性能。仍不能据此否定所有分块或共享子集方案。

### 4. 跨 query 重用

| B | BIGANN 同 ID 冗余 occurrence 比例 | 唯一4KiB页冗余 occurrence 比例 | dense-union 有用配对比例 |
|---:|---:|---:|---:|
|8|0.0092%|0.1448%|12.5012%|
|32|0.0657%|0.5552%|3.1271%|
|128|0.1576%|2.2143%|0.7825%|

比例定义为各 query 集合大小之和减去并集，再除以前者；它不是共享 pair 数量，也不证明这些 query 在原系统里同时在途。连续 trace 组批保留原顺序。

本节 BIGANN 复用表、0.7825%/约127.8倍配对和后面的页字节账本均来自全部1,024条 trace，包含前128条 calibration；性能确认子集另为后896条，不能混用总体口径。

额外逐字节检查全部1024条的128-byte向量：B128 跨 query 同内容重用 **0.157641%**，与同 ID 重用基本相同。内容合并相较 ID 合并额外减少的 occurrence 仅 **0.049346%**，主要为 query 内重复；不同 ID 的结果语义仍保留。

T2I 完整列表扫描不同：B128/B1024 的有效配对数除以唯一候选向量数分别约 **7.63/59.46**。按 list 组织合法矩形可以利用这个结构；若无差别地对全批候选并集做矩阵乘，有用配对仍只有约 **5.96%/5.81%**。重用机会与实际 DRAM 读取减少不是同一指标，本轮没有 DRAM counter。

## 同语义的性能比较

BIGANN：GPU 服务图时间，896条确认 query、每条件3轮。专用核从9个合并访存、SoA、分块融合和 DP4A 变体中，以独立 calibration batch 的 GPU 时间冻结。全部存档答案逐位匹配旧 `(distance, ID)` keys。

每个B的calibration仅使用 row0 开始的首B条 query，每个变体5轮、按median冻结；B<128时没有调参遍历全部前128条。

| B | 冻结专用核 | 专用核 ms/批 | FP16 batched ms/批 | FP32 batched ms/批 | FP32 grouped ms/批 |
|---:|---|---:|---:|---:|---:|
|1|warp DP4A|0.032694|0.052469|0.062990|0.094598|
|8|fused DP4A, tile256|0.090731|0.222059|0.332236|0.464094|
|32|fused DP4A, tile256|0.244955|0.793344|1.235322|1.715200|
|128|fused DP4A, tile256|0.815153|3.095503|4.862781|6.741236|

FP16 能精确表示这些 uint8 值，FP32 累加的整数范围也满足精确性；这不是降低精度换来的对比。专用核最优只指已实现的9个变体，不是对所有已有 kernel 的最优性证明。原普通 host-payload 结果另保留在 `bigann-main-v2`，没有把 Python 提交、CPU复制或 PCIe 时间叫作 GPU 固有残余。

另补充 lossless signed-INT8→INT32 路径：将向量与 query 同时减128保持 L2 完全不变，测试 cuBLAS 的 N1 与 N4（后三列补0）两臂。两者 API 均成功，并不需要把 N4 误称为硬件强制最小列数。最终 `int8-tracegraph-v2` 的全部896条×3轮均值如下；每次图前也有同stream、图外32MiB触碰，且全部三轮答案存档，区别于保留的无额外触碰v1控制。

| B | INT8 N1 ms/批 | INT8 N4 ms/批 |
|---:|---:|---:|
|1|0.052093|0.053020|
|8|0.219398|0.238949|
|32|0.799366|0.876617|
|128|3.133147|3.443566|

这是精确整数基线，包含转换/norm、矩阵、key恢复与完整top10。N4的API配对/score位置是所需N1的4倍，其余三列不进入结果。它没有改变当前实现族中专用精排核领先的结论。硬件指令利用率仍不由接口成功或吞吐反推。

T2I：全部2048条、每条件2轮，FP32语义；所有 route 与 top10集合一致，recall@10=0.993798828125。

| B | 最强已测专用逐 query scan | 最强已测融合矩阵+top10 | padded cuBLAS | exact grouped_fast |
|---:|---:|---:|---:|---:|
|128|85.959 ms|22.842 ms|25.697 ms|29.113 ms|
|1024|681.489 ms|78.652 ms|51.055 ms|51.577 ms|

最初逐对象构造 grouped 描述符的版本很慢。向量化 host arrays 与指针表后，host metadata 从约49ms降到0.182ms；旧版本约125/162ms的结果仅作为实现诊断，未拿它当强基线。消除显式 padding、减少 score storage 后，与分桶路径仍有相近吞吐。当前数据不支持“API 显式 padding 就是剩余主瓶颈”；内部 tile 空槽的独立时间贡献尚未通过单因素干预隔离。

## GPU 余下时间落在哪里

以下为 CUPTI 实际 kernel activity，区别于上述无 profiler 的 graph/wall；单个代表真实批次，插桩可能影响时间。列入表的有效采集均验证输出且0 errors/drops/invalid timestamps。

![真实CUPTI阶段时间；不同面板的批大小不同，柱长为所列kernel活动之和，不是端到端wall](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/anns-distance-shapes-2026-11-19/gpu_phase_times.png)

- T2I/B1024 exact grouped：矩阵 **30.135ms**，局部 top10 **19.254ms**，最终合并 **0.853ms**。padded bucketed 对应 **30.944 / 17.196 / 0.815ms**。最强路径已把 host metadata 压到较小部分，矩阵与局部选择共同占据 GPU 服务主体。
- BIGANN/B128 FP16：转换与 norm **1.661ms**，矩阵 **0.955ms**，局部 top10 **0.435ms**，key转换 **0.084ms**，最终合并 **0.025ms**。实际选择 WMMA/TensorOp-named kernel；这不是 Tensor Core counter 或利用率测量。
- BIGANN/B128 专用融合：距离与局部选择一起 **0.811ms**，最终合并 **0.025ms**。非融合 coalesced 路径为距离 **0.720ms**、局部选择 **0.435ms**、合并 **0.025ms**。融合有效，但不能把融合核内部强行分解成独占的 memory 与 ALU 时间。
- INT8/B128 的独立 activity：N1 的转换/norm约 **1.468ms**、矩阵约 **1.391ms**、局部选择约 **0.435ms**；N4 对应约 **1.403 / 1.745 / 0.435ms**，key恢复及最终合并另计。两者实际 kernel 名为 `gemmSN_kernel_int32<...>`，名字里的 `cublasGemvTensorStridedBatched` 不能作为执行 IMMA/Tensor Core 的证明。它是已验证的普通 cuBLAS INT8 对照。

预先储存转换格式可以省去转换pass，但需另计表示容量、供给字节和布局；当前FP16矩阵kernel本身的0.955ms已经高于专用融合kernel的0.811ms，不能仅凭去掉转换就宣称能胜过完整专用精排。这仍是当前内核实现族的证据，不能排除更好的库调参或专门实现。

因此，低重用精排的残余定位到直接向量处理与局部选择的融合 kernel；完整列表扫描的残余定位到矩阵加局部选择。**还不能用这些记录断言两者都是纯 DRAM-bound，或者计算单元已经打满。** NCU counter 权限受限；nsys 因固定 `/tmp` 所在盘满失败，后用普通 CUPTI activity API 获取时间线，没有取得额外权限。

## 对 HBF 的含义

本实验用 GPU residency 移除了前置存储/链路供给，仍保留 GPU 对 HBM 的读取；它不是 HBF 硬件测试。B128 的专用精排约 **6.37µs/query**，按每 query **2.64MB 原始 record** 可折算为约 **415GB/s 的 record 消费等价率**。这不是实测 HBF 带宽交叉点或整体吞吐上限：尚未测量 DMA 写入与 GPU 读算的争用、record→消费布局的重组，以及候选生成的 GPU 竞争。若直接从 HBF 执行 load，其访存延迟与带宽路径也不能由 HBM-resident 结果替代。

原真实 SSD 地址 trace 每 query 只有2.64MB record，却涉及平均42.215MB唯一4KiB页；record对页的字节利用率为6.2537%。这是当前 SSD 布局/粒度的测量，不能直接替代 HBF 页大小、sense供给、bank映射或外部链路字节。接口峰值变高不等于有效 record 供给同等提高。

目前应撤回“跨 query 共享候选必然让 GEMM 获益”和“API padding解释所有GPU浪费”这两个前提。保留的事实是：合法配对密度、实际内核 tile、数据表示转换和局部选择共同决定合适的 GPU 路径。此处尚未证明残余无法被已有的 tile选择、kernel融合或算法筛选解决，更没有证明必须改 HBF controller。

## 可复核证据

- [完整GPU确认与独立审核](AUDIT_BIGANN_RESIDENT.md)：43,008个存档 query 输出，全部匹配旧 reference。
- [最终匹配INT8独立审核](AUDIT_BIGANN_INT8_V2.md)：24份答案、21,504个存档 query 输出、3轮覆盖及同stream图外缓存扰动全部通过；[完整INT8结果](INT8_RESULTS.md)保留无额外扰动v1和失败profile wrapper记录。
- [原始主/union审核](AUDIT_BIGANN.md)、[stream错误与修复](STREAM_ORDERING_AUDIT.md)：第一次失败主运行与旧 wrapper 保留，未作为性能证据；修复后重新跑边界与全部真实确认。
- [T2I结果](t2i/FINDINGS.md)、`t2i/results*.json`、routes、answers及跨方法审核。
- [真实kernel activities](activity/ACTIVITY_FINDINGS.md)、JSONL、分类汇总、独立graph阶段控制和实际kernel几何。
- [页字节账本](bigann/byte_accounting.md)、[逐字节重用检查](bigann/vector_content_reuse.md)、原始trace候选导出manifest和哈希。
- [最终报告审核](AUDIT_REPORT.md)记录统计集/确认集、单批与全trace、缓存操作、表示与HBF边界的审阅与修正。

本报告支持距离阶段的实证筛选与适用边界，不等价于证明整体 HBF+ANNS 设计已通过强基线门槛或构成 OSDI/VLDB 贡献。
