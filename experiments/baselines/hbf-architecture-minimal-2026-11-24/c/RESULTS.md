# C：GPU 到达即扫描与完整提前物化的实测结果

本轮完成了真实 GPU、真实完整页 H2D 的闭环，不是 HBF 实测。实际 GPU 是使用 GDDR6 的 RTX A6000；HBM 仅指待研究架构中的显存层，不能把本轮标成 HBM 硬件测量。结论限于 LAION10M、8 GiB GPU 算法预算、最多128条 ready query 的容量点。未修改 controller 或 FTL。

## 结果

| 实现 | 测试规模 | Service QPS，三遍 | Recall@10 | 实际外部 H2D |
|---|---|---|---|---|
| C-direct：到达即 FP32 SGEMM＋mask＋分层 top-10 |4096×3|116.132、115.811、116.923|.9713867|392.017 GB /4096条|
| P1：native IVF-PQ256候选＋合并页＋stream 精化 |128×3|521.001、517.531、519.808|.97421875|约24.23 MB /128条|
| P2：完整 route-page 提前物化＋同一 PQ/stream 精化 |128×3|122.120、119.873、113.228|.97421875|14.973 GB /128条|

C-direct三遍输出逐 ID 完全相同；按 query 样本计算的正态近似单侧95% recall下界为.969246。P1与P2的三遍最终答案也逐 ID 相同。P1/P2仅是128条查询的窄控制，不应包装成4096条结果。

正式数据：

* [C-direct汇总与质量检查](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/hbf-architecture-minimal-2026-11-24/c/evidence/direct4096-sgemm-formal-v1/analysis.json)
* [C-direct配置、内存及源码指纹](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/hbf-architecture-minimal-2026-11-24/c/evidence/direct4096-sgemm-formal-v1/config.json)
* [C-direct逐窗口/逐chunk时间线](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/hbf-architecture-minimal-2026-11-24/c/evidence/direct4096-sgemm-formal-v1/timeline.jsonl)
* [P1/P2独立交叉检查](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/hbf-architecture-minimal-2026-11-24/c/evidence/paired_control_analysis.json)

## 实际比较的语义

数据是10,004,480条512维FP32向量，原始 squared L2，无归一化。tune为查询0:512，holdout为512:4608，目标recall@10≥.96。所有路径使用相同4096个 coarse 分区和真实row-major布局。逻辑4 KiB页恰好装两个向量；fbin的8字节文件头不属于逻辑数据页。路由到一个list，并不意味着其raw vectors在文件中连续。

C-direct在GPU显存仅保留coarse路由、labels/list map及实际raw页缓存，没有保留或运行PQ。路由选中nprobe1280，来自tune coverage；native GPU路由、构造真实page union、元数据回传、host gather、H2D、GPU评分与返回答案都在端点计时内。每个已到页立即参与评分，跨chunk只归并top-10。

native cuVS filtered brute-force和显式cuBLAS FP32 SGEMM都做过真实页、独立FP64正确性核验。后者采用本线程既有小N工作中的warp top-10方式扩展至L2，并关闭TF32。相同128-query新host/pool pilot中，native BF为84.38QPS，SGEMM为110.03QPS，因而正式选择SGEMM，未把默认native kernel的低效当作不可消除GPU瓶颈。

P1/P2则同用官方IVF-PQ256、nprobe1408、R64、FP16 LUT、FP32内部/最终距离、internal batch128，以及A实现的到达即stream精化。冻结代码副本及原始hash在[evidence/paired/origin.json](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/hbf-architecture-minimal-2026-11-24/c/evidence/paired/origin.json)。P2仍执行一次native全局PQ；它不是块到达即执行局部PQ的完整设计。

**P2特意承诺drain完整route-page union。** 当resident PQ已经产出候选时，它仍读取剩余页，所以这个结果不能否定“取消尚未发出的无关预取”策略。C-direct没有resident PQ，完整扫描才是该算法自身的要求。

## 预算和输入可见性

每个128-query窗口完成后才发布下一窗口；没有借用未来query或免费预计算holdout路由。cache rank仅由tune生成，未观察页按固定seed补齐，实际GPU缓存已填满所分配容量。

C-direct使用RMM的8 GiB硬limiter，CuPy复用池的reserved块同样计入。正式峰值8,445,736,199 B，小于8,589,934,592 B。实际raw cache为7,817,441,280 B；三槽GPU staging和pinned host staging各192 MiB。缓存映射、list order、labels、coarse centers、输出和workspace均包含在预算内。CUDA context另列。

P1峰值8,562,525,696 B，P2峰值8,477,714,944 B。P2额外路由元数据及workspace占用使其真实cache从P1的1,356,874页降至1,297,621页，属于同总预算下的算法成本。P2的reserve128 MiB试验被8 GiB limiter拒绝分配额外44 MiB；该失败保留，不计作性能结果。改为reserve256 MiB后通过。C-direct依据已测workspace将reserve由768缩至384 MiB后才进行正式测试。

所有正式host端点先在同一raw memmap上逐页只读prefault，启动开销和rusage记录在config。实际gather使用共同的C++完整页memcpy，最多6个workers；算上main/producer不超过8个活动供给线程。host预热只定义本轮host-RAM供应条件，不是GPU cache命中或HBF收益。

## 可以解释什么，不能解释什么

正式C-direct每条查询平均真实读取95.707 MB。其dense SGEMM实际query-vector配对数是路由合法配对的3.52985倍。这是实际route union在128-query窗口内几乎覆盖全库、而dense GEMM给各query计算了额外配对；**不是大量GEMM padding**。这项开销不能仅靠提高传输带宽消除，但进一步按合法配对组织kernel仍是独立优化空间。

初版NumPy单线程gather的native端点只有16.8QPS；统一6-worker gather和GPU内存复用后native提升到84.4QPS。因此旧实现的大量开销已经被普通host优化消除，不能迁移成HBF特有矛盾。

正式首遍4096条的route区间合计0.637s、host gather合计14.189s、copy event区间合计15.803s、scan event区间合计7.889s，端到端service为35.270s。这些阶段可重叠，不能相加。CUDA event区间还可能包含CPU发射间隙，**不是active GPU kernel时间**。

首次nsys的NVTX capture未产出报告，后续已通过cudaProfilerApi补采并独立提取CUPTI区间并集。排除整卡占用异常的旧profile后，新的128-query诊断中C-direct的kernel union为268.719ms、memcpy union为520.201ms、两者overlap48.808ms；CAGRA分别为5.161ms、2.140ms、0.01498ms。物理占用回到正常基线，采样未见其他同卡compute PID；有限采样仍不能保证连续独占。不能把这一个128-query profile外推为4096条的利用率。完整方法、证据限制及固定full-drain交付字节下界见[PROFILE_AND_LOWER_BOUND.md](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/hbf-architecture-minimal-2026-11-24/c/PROFILE_AND_LOWER_BOUND.md)。

结合已实现的resident graph/code与无raw精化压缩参照，只能在这个容量点判断raw扫描/完整提前物化是否必要；本报告不独立认证其他agent的正式结果。8 GiB/10M约859 B/vector，可以容纳完整压缩表示；1B/80 GiB约86 B/vector的驻留能力不同。不能从本点输赢推出所有GPU+HBM+HBF组织无空间，更不能推出必须改controller。

## 复现与证据位置

服务器目录为`/home/kec23008/hbf-architecture-minimal-2026-11-24/c/`。完整route数组保留在服务器，以便从共享list order与cache rank重建实际请求集合；本地已同步compact config、timeline、answers及分析。

正式C源版本是[raw_bench_formal_v1.py](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/hbf-architecture-minimal-2026-11-24/c/raw_bench_formal_v1.py)，其依赖hash在正式config。主要命令参数为：

```text
CUDA_VISIBLE_DEVICES=1 NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=8
gpu-anns/bin/python c/raw_bench_formal_v1.py
  --shared a/shared/pq64 --rank c/rank-direct1280.npy
  --nprobe 1280 --kernel sgemm --start 512 --count 4096
  --batch 128 --repeats 3 --reserve-mib 384 --out NEW_DIRECTORY
```

共享数据路径与GT固定在源码；`--out`必须是新目录。P1/P2冻结副本需`PYTHONPATH`指向实验根目录的`shared/`，使用`c/paired/bench_stream.py`，以及上述同一PQ/precision参数。

大B128 SGEMM曾出现`CUBLAS_STATUS_NOT_INITIALIZED`。只改`LD_LIBRARY_PATH`没有解决；已在8 GiB limiter内、cuVS import前prewarm同形状SGEMM，并在config记录实际loaded libraries。小FP64核验、实际128端点及4096×3均通过；具体底层库故障机制尚未证明。复现脚本为`failure_load_order.py`，失败不作为性能数据。

人工visibility gate已独立静态复核两轮：新版使用`virtual_begin=max(previous_end, actual_copy_submit)`，有限slot直到GPU消费完成才归还，且底层copy event仍被等待；wrapper的active setter已修复。它是可执行的人工serial服务干预，不能模拟比真实供应更快的HBF，也不是bank/sense模型。

## 独立审核补充

用于选择native BF与SGEMM实现的128-query pilot使用了512:640，与完整评估集512:4608重叠。因此这里的“holdout”仅指与本轮质量/缓存调参0:512不重叠，不能称所有评估查询均未用于实现选择。正式报告另分析640:4608子集，且不将pilot时间与4096正式时间拼接。
