# 真实 ANNS shape：小 query tile、融合 top-k 与异步流水线复测

2026-11-20。主 kernel、流水线、额外调度控制和统一独立审核均已完成；GPU 已释放。

**当前测量支持用户的质疑：此前默认 grouped GEMM 的低效率不能解释为不可消除的 GPU 瓶颈。** T2I 通过真实 CUTLASS tile、资源配置及 top-10 调优，完整端点明显改善；BIGANN 的低复用 rerank 则仍由专用 DP4A 胜出。两个 workload 不应合并成同一种 GEMM 结论。

## 固定的比较条件

- 同一台 cloudsys02、同一张 RTX A6000 GPU1，UUID `GPU-474505f8-4b3d-0ba7-65de-8014425baee0`。正式性能工作串行执行，编译/早期 smoke 与正式测量分开；未锁频。
- 共同 32 GiB GPU 上限，明确保留每个实现的实际分配账本；不同实现不要求使用同样多的临时空间。隔离 serial/async 调度作用的对照使用相同数量、相同形状的缓冲槽。
- T2I：10M × 200 FP32，原 IVF4096/nprobe256，原 2,048 query 和路由，完整 raw-list scan；禁止 TF32，保持原 top-10 集合及 recall。独立 validation 调本轮参数；这批确认 query 在历史实验中已使用，**不称从未观察过的科学 holdout**。
- BIGANN：原 GPU PQ producer 导出的 1,024 × 20,000 个 uint8 D128 候选；前 128 query 调参，其余 896 确认。平方 L2、原 ID tie break、完整 uint64 distance/ID key 与旧 reference 逐位一致。FP16 输入精确表示 uint8，FP32 累加范围保持整数精确；没有降低答案精度。
- 每个确认配置三轮，保留所有输出、配置、日志和失败记录。T2I 为 CPU query→CPU top-10 完整 resident-index 端点；BIGANN 分别报告 resident graph 消费和包含供给的完整有限流。无物理 HBF、NVMe、embedding 或请求到达排队测量。

## T2I：默认库开销确实能消除相当一部分

以下均为本轮配对确认的平均 **ms/batch**，含 routing、grouping/packing、计算、完整 top-10 和结果返回。

| 实现 | B128 | B1024 |
|---|---:|---:|
| 精确 shape cuBLAS grouped + 1024 selector | 27.284 | 51.539 |
| 强化 bucketed cuBLAS + 四 warp top-k | 25.963 | 42.264 |
| 旧最强专用 fused SIMT | 23.159 | 79.216 |
| 调优 CUTLASS + 分离 top-k | 16.476 | **31.782** |
| 调优 CUTLASS + 融合 top-k | **15.184** | 36.035 |

B128 相对既有最强专用实现，端点时间下降约 **34.4%**；B1024 相对强化 cuBLAS，下降约 **24.8%**。这是不同实现组合的完整端点对照，不能全部归因于内部 padding 一项。

本轮实际编译、验证并调优 query 轴 8/16/32/64 的配置、候选轴 128/256、两档资源设置、独立 512/1024 selector 和融合 selector。CUTLASS 中 query 轴是 **M**，与先前 cuBLAS 记法中的 N 对应；不能因为转置而调错轴。

最小 tile 并非最终赢家：

| 确认配置 | query × candidate tile | 有效配对 / tile 容量 | score materialization | 局部 top-10 输出 |
|---|---|---:|---:|---:|
| B128，分离 | 32 × 128 | 23.17% | 297.3 MB | 19.4 MB |
| B128，融合 | 32 × 256 | 22.59% | 0 | 36.8 MB |
| B1024，分离 | 64 × 128 | 62.89% | 2,378.4 MB | 85.5 MB |
| B1024，融合 | 64 × 256 | 61.27% | 0 | 294.4 MB |

这里是几何比例，不是硬件 FMA、SM 或 DRAM 利用率。B128 最快实现仍有大量 tile 空槽，但端点更快。因此优化目标不能是单独最大化几何比例。

B1024 分离版本的实际端点内 event envelope 为 GEMM 21.938 ms、局部 top-10 6.906 ms、merge 0.785 ms；融合版本对应融合阶段 31.599 ms、merge 2.519 ms。省下 score 写回并不足以补偿本实现更慢的融合执行及更多 partial results。这些是带调度间隙的阶段区间，不冒充纯 kernel 时间或不可突破的硬件下界。

独立审核已验证 270 份答案、61,440 次 query 输出和 90 份路线；全部旧 reference 一致，recall@10 = 0.993798828125。详见 [T2I 子报告](t2i/RESULTS.md) 与 [独立审核](AUDIT_T2I_CONFIRM.md)。

## BIGANN：调 GEMM 后，专用 distance kernel 仍然更强

真实 CUTLASS 家族包括 FP16/FP32-accumulator query tile16、候选 tile64/128/256，以及 FP32 SIMT query tile4/8/16、候选 tile128；比较合法 API query padding、融合／分离 top-10，并保留旧 B1 胜者 warp-DP4A。共 58 个合法候选参与本轮校准。API 补到多行与实际内部 tile 大小分开记录。

B128 resident 消费端点，含必要 conversion、distance 和完整 top-10，32 MiB 缓存扰动在同一 stream、计时 graph 之前：

| 配置 | ms/batch |
|---|---:|
| 专用 DP4A + fused top-10 | **0.819** |
| 调优 CUTLASS + 分离 top-10 | 3.023 |
| 调优 CUTLASS + 融合 top-10 | 2.940 |
| 与融合版本相同 mainloop，分离 top-10 | 3.021 |

因此不能用默认 grouped GEMM 的时间代表这个 workload 的 GPU 消费成本；专用 kernel 已绕开大部分不合适的矩阵计算／转换组织。调优 GEMM 没有推翻本轮专用 kernel 的胜出，但也不证明 0.819 ms 是最优下界。

### 同三槽、同 CUDA Graph 的实际供给流水线

主对照含 mmap→pinned staging、H2D、conversion/计算/top-10、D2H、槽等待、CPU 答案复制和完整排空。使用三个相同分配的槽，serial/async 均有各槽 CUDA Graph；主流水线没有人为加入逐 chunk 的 cache flush。以下是 **896 query 总 ms**，不能与上面的 ms/batch 混用：

| 计算实现 | 串行 | 异步 |
|---|---:|---:|
| 专用 DP4A | 273.225 | **191.017** |
| 调优融合 CUTLASS | 288.085 | 192.352 |

异步后两个实现的总时间接近，说明在这条供给路径上，resident 算子时间差不能直接转换为完整吞吐差。该观察不自动等价于 kernel 与 H2D 重叠；需要下面的实际时间线区分 host staging 与 GPU copy/compute。

另做 **pinned-ready** 诊断控制：确认 payload 预先全部准备在 pinned host memory，初始准备不在控制端点内；同控制的 serial/async 分配相同。额外 pinned payload 为 2,365,554,688 bytes，总 pinned allocation 为 3,379,394,560 bytes，准备耗时 1,452.965 ms，单独列出。

| 计算实现 | pinned-ready 串行 | pinned-ready 异步 |
|---|---:|---:|
| 专用 DP4A | 99.510 | **94.447** |
| 调优矩阵赢家 | 114.342 | 96.568 |

这支持将当前主机 staging 与供给成本分开，不把 replay 中的 CPU 拷贝算成 GPU 的固有瓶颈。此控制使用额外 host memory 且排除准备成本，不能冒充主端点的免费加速。

独立审核已验证 156 份答案、139,776 次 query 输出、全部覆盖和冻结选择、same-mainloop 对照以及三槽资源账本，见 [BIGANN 独立审核](AUDIT_BIGANN_MAIN_V2.md)。

## T2I：保留 query/list 复用后再检验异步

先在 validation 上分别选择 query-partition 与 list-partition 方案，再在完整确认集三轮复测。list-partition 将每个 list 的完整 query group 分给唯一分区，不减少组内复用；各分区完整 top-10 后再在 GPU 上 merge。routing、分组、提交和最终排空全部计时。

| 端点 ms/batch | B128：融合赢家 | B1024：分离赢家 |
|---|---:|---:|
| 未分区，本轮流水线配对控制 | **15.207** | **32.110** |
| 两个 query 分区，串行 | 27.310 | 46.014 |
| 两个 query 分区，两 stream | 27.446 | 45.722 |
| 两个 list 分区，串行 | 16.324 | 32.743 |
| 两个 list 分区，两 stream | 16.089 | 32.384 |

同一分区策略的 serial/async 保持相同 scratch 形状；跨 query/list 策略只保证同一 32 GiB 上限，不谎称相同临时空间。简单切 query 的损失包含共享减少，不能归结为并发本身不好。保留 group 的异步版本也未在这轮超过未分区实现。

CUPTI 显示原 list-partition 两 stream 的跨流 kernel 交集仅 B128 0.060 ms、B1024 0.383 ms；这包括其他 GPU 阶段，不能全部算作两个 GEMM 的重叠。该事实只能说明当前实现并发有限，不能证明 GPU 已饱和。

为排除 host wrapper 的明显串行化因素，另做 B1024 的同轮配对控制；所有准备仍位于 CPU query→CPU 结果计时内，原冻结实现保留，独立新实现与原实现的设备 kernel SASS 逐项一致：

| host 调度控制，ms/batch | 未分区 | 两 list 分区串行 | 两 list 分区异步 |
|---|---:|---:|---:|
| 原 wrapper | 32.956 | 33.807 | 33.118 |
| kernel 属性只在首次配置 | 32.536 | 33.755 | 33.302 |
| 一次性配置，先准备所有 plans 再 dispatch | 32.735 | 34.090 | 33.593 |

后两种异步 capture 的跨流 kernel 交集分别为 0.388 / 0.372 ms，仍很小。未发现移除这两种 wrapper 因素即可恢复的大收益。该控制与前面主表是不同测量轮次，**不跨轮相减解释小差异**；结论限于这个有限实现集合，不升级为普遍并发上限。原二进制的 24 组 resource/config/fuse 属性设置和查询返回值均已独立验证成功。

## BIGANN：时间线区分两种重叠

本轮只把实际时间戳交集称为 overlap。以下全部为独立 CUPTI 诊断 capture，**不替代前面的普通 wall 时间**。主路径诊断先完整 warm 同一 896-query 区间，旧的首次访问 mmap 区间的捕获单独保留。

| 路径与实现，B128/896 query | 诊断 span | host staging ∩ H2D | kernel ∩ H2D |
|---|---:|---:|---:|
| 普通供给，DP4A 串行 | 271.632 ms | 0 | 0 |
| 普通供给，DP4A 异步 | 206.326 ms | 75.321 ms | 0 |
| 普通供给，矩阵串行 | 289.253 ms | 0 | 0 |
| 普通供给，矩阵异步 | 201.867 ms | 75.828 ms | 0 |
| pinned-ready，DP4A 异步 | 94.514 ms | 无 payload staging | 5.091 ms |
| pinned-ready，矩阵异步 | 96.865 ms | 无 payload staging | 18.513 ms |

时间线显示，普通供给存在大量 host staging 与 H2D 重叠；本次未观测到 kernel/H2D 重叠。它支持区分重叠机制，但不能将单次诊断 capture 当作普通计时收益的完整因果分解。pinned-ready 路径中，H2D 区间并集约 93.47–93.49 ms，DP4A / 矩阵 kernel 并集分别 5.928 / 21.550 ms；除末批排空外，多数计算被 H2D 隐藏。此时测得的端点主要由这条 H2D 供给路径决定。没有把约 25 GB/s 的主机到 GPU 传输解释为 HBF 带宽。

![BIGANN pinned-ready 两种计算实现的实测流水线](bigann_pinned_ready_timeline.png)

图为相同 896 query、B128、同一物理 GPU1 的独立 CUPTI 捕获，横轴统一；D2H 太短而几乎不可见。蓝色为 kernel，橙色为 H2D；不以图中 span 替代普通计时的吞吐。

## 剩余判断

目前可以改变的研究判断是：**默认 grouped kernel 的浪费不是已证实的 ANNS 硬件固有限制；先把软件基线做强是必要的。** 本轮得到的改进都没有修改 controller。剩余 kernel、selection 或供给阶段的时间，尚不能证明已达到 GPU 算力／内存带宽上限，更不能直接外推到 HBF 的 sense、bank 或链路瓶颈。

## 可复核性与已修正失败

- 小 query tile 初版遇到 CUTLASS loader 线程映射与 shared-storage 不匹配：BM8/BM4 的多余 loader 行写入合法操作数地址。已通过减少 warp 修复；所有错误输出、失败 source/build 留存，不作为性能证据。独立 header 地址证明和检查见 [源码审核](SOURCE_AUDIT_CHECKPOINT.md)。
- 修复后的 T2I BM8/16/32 各自在 74,367,638 个真实 scores 上与独立顺序 FP32 FMA 参考一致；BIGANN smoke 对逐候选整数 key 和原 top-10 检查通过。
- BIGANN main-v1 因结果保存函数参数重名中止，主结果仅来自完整 main-v2；未选择性保留失败运行的性能样本。
- CPU timing 与 CUPTI capture 分开。性能计数器访问当前受 `RmProfilingAdminOnly: 1` 限制；本轮不以 activity duration 冒充硬件利用率。
- [执行协议](PROTOCOL.md)、[独立审计协议](AUDIT_PROTOCOL.md)、[原始结果重算](recomputed_summary.json)、[重算脚本](summarize_all.py) 与源码／输出均保留。原始 2026-11-19 工件未修改。
- [流水线和活动记录的最终独立审核](AUDIT_PIPELINE_ACTIVITY.md)：T2I pipeline 的 61,440 次输出、最后 control 的 55,296 次输出、全部 route SHA、三轮覆盖和 scratch 几何通过；30 条 CUPTI 以独立整数区间积分复核，均无 drop/error；BIGANN 10 条诊断的全部答案也逐位匹配旧 reference。

实现依据：[CUTLASS 的 tile 与流水化说明](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md)、[grouped scheduler 文档](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/grouped_scheduler.md)、[CUDA 异步供给要求](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#asynchronous-and-overlapping-transfers-with-computation)。这里的自定义 CUTLASS grouped dispatch 不冒称官方 persistent grouped scheduler。
