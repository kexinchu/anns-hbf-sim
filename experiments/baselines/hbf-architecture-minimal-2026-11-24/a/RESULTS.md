# A：常驻压缩检索与终端精化的实测结果

在本次 LAION10M / 8 GiB GPU 预算点，**达到 recall@10 ≥ 0.96 并不要求读取外部原向量**。作者原生 IVF-RaBitQ 的 9-bit 配置已完成 GPU 闭环：固定检验集合上的 recall 为 **0.97443848**，两轮 **2792.86 / 2806.69 QPS**，外部 raw 读取为零，设备分配峰值 **6,121,777,411 B**。这构成一个需要保留的强兼容参照，不是对所有算法、码率或容量点的最优性证明。

另一方面，真实执行的供给条件干预改变了两个 IVF-PQ 配置的排序。这说明应把表示精度、候选量、缓存和供给成本一起考虑；它**不能证明 HBF 实际落在哪个区间，也不能推出需要改 FTL/controller**。

## 比较契约与证据范围

- 数据：LAION10M，N=10,004,480、D=512、原始 FP32 squared L2；没有 normalization 或 IP lifting。
- 参数选择用 queries 0:512；固定检验集合为 512:4608。端点选参时缓存只训练于 0:256、计时选择用 256:512；最终缓存重训于 0:512。R32 和 9-bit 是有记录的后续控制，继续只在 tune 上选参，但复用了已经使用过的检验集合，不能称为全新盲测。
- Primary workload：最多 128 条 ready query，一批完成后才接收下一批；批内允许异步供给/计算，不预看下一批。这里没有线上 arrival process、排队或 batching-wait 测量。
- GPU algorithm allocation 上限 8 GiB，CuPy pool 已保留的块也计入；CUDA context 单列。页供给采用 6 个 OpenMP workers；pinned staging 为 3×64 MiB，低于 1 GiB。
- 外部后端是**真实 host RAM gather + PCIe H2D**。raw readonly base 约 20.49 GB 单列。每次完整读取逻辑 4 KiB payload page，文件偏移为 `8 + page*4096`；这不是 NVMe 物理页或 HBF sense/bank trace。
- 所有正式端点先统一只读 prefault host 映射，单列该准备成本；device-cache=0 不会因此变成 GPU cache hit。端点内记录 minor/major fault，正式结果 major fault 均为零。
- 正式 loop 计时不夹入逐 batch GC、GT 计算或文件 flush；这些记账移到 pass 后。service/loop 均保留，不能把 CUDA API 跨度当 GPU busy-time 下界。

## 可行的 resident-only 参照

| 配置 | tune 冻结点 | 检验 recall@10 | 测量 pass QPS | RMM serving 峰值 | 外部 raw |
|---|---|---:|---:|---:|---:|
| RaBitQ 8-bit | QUANT4, nprobe=2048, B=128 | 0.96767578 | 2597.72 / 2596.25 | 5,495,548,419 B | 0 |
| RaBitQ 9-bit | QUANT4, nprobe=1792, B=128 | 0.97443848 | 2792.86 / 2806.69 | 6,121,777,411 B | 0 |

9-bit 只新增预先限定的 QUANT4/QUANT8 × nprobe 1792/2048 四个 tune 点；选定后才执行其检验。9-bit recall 的 query-bootstrap 95% interval 为 [0.97268005, 0.97597656]。建库 native build+serialize 计时 14.2128 s、RMM 峰值 26,640,437,256 B，单列于 serving；该建库计时不含此前 host input load。

原生 C++ driver 计时覆盖 query H2D、native search、result D2H 和同步。完整首个 pass 用于 warmup。**Driver 只保存最后一个 pass 的结果 IDs，因此 recall/输出合法性审计核验的是保存的最后 pass，不能声称每个计时 repetition 的质量都分别核验。**

9-bit 运行全程保存了 199 次 NVML 快照，以及六个真实 child PID 的开始/结束记录；没有观察到同卡外部 compute PID。采样是约 250 ms 加工具调用时间，并非连续监控证明。8-bit 旧结果没有这一整段监控，保留其原有证据边界。

作者源码仓库为 `Stardust-SJF/cuvs_rabitq`，clean commit `33d1de70fba2bd86390ea5915c62917c3a85c2ff`。8-bit `index_params` 继承 `common.hpp:112` 的 `L2Expanded` 默认值，9-bit driver 显式设置同一 metric。完整 headers、hash 和 library SHA 已归档。9-bit 有独立源码/二进制/输出目录，没有覆盖 8-bit 工件。

## 实际完成的两码率端点

两者共享相同的 4096 coarse centroids 和全库 labels，均逐位核对；nprobe 固定 1408。PQ256 的独立建库没有保持相同 centroids，被拒绝作为受控比较。后续 PQ128/PQ256 使用官方 cuVS kmeans 在共同 residual 上训练码本，再由 native `build_precomputed`/`extend` 构建和搜索。

每码率实测 internal batch 16/32/64/128，以及 native refine 与页到达即评分的 stream 路径。选定参数如下，缓存按真实 workspace 需求和同 8 GiB 上限分配：

| 表示与候选 | internal batch | device cache | 检验 recall | loop QPS（两轮） | 实际 H2D bytes / 4096 queries |
|---|---:|---:|---:|---:|---:|
| PQ128 B/vector，R=2048，stream | 32 | 6,359,076,864 B | 0.97221680 | 825.20 / 833.37 | 15.8003 GB |
| 同上，无 device cache | 32 | 0 | 0.97221680 | 约 699.33 平均 | 29.8881 GB |
| PQ256 B/vector，R=64，stream | 128 | 5,557,755,904 B | 0.97871094 | 约 524.86 平均 | 0.7740 GB |
| 同上，无 device cache | 128 | 0 | 0.97871094 | 约 521.86 平均 | 1.0719 GB |

PQ128/PQ256 serving 峰值分别为 8,585,836,528 / 8,562,621,952 B，均低于 8 GiB。完整每个 repetition 的答案均保存；这四个端点的重复答案逐 ID 相同。native PQ 边界候选数组并非逐次完全相同，因此实际读量/请求 hash 按每轮保存，不能说“每次逐请求 trace 完全相同”。

高码率另补了原先 tune 已合格的 R32，避免把保守 R64 当成已充分优化。R32 的 8 个 tune 配置没有超过 R64 的最快 tune 点；其选定 stream/internal128 在固定检验集合上为 recall 0.97285156、505.89 / 505.98 QPS、约 0.3886 GB raw H2D。R64 和 R32 都保留在参照集合中。

PQ64 经编码审计，抽样最近子码一致率 100%，identity rotation 与 rotated centers 相符，但 residual 相对重建误差约 32.16%；在已测试候选范围质量不足。本结果不证明所有低码率算法都失败。完整页附带 sibling 的 tune coverage 检查，在所测五个 PQ/R 点均没有增加 GT10 覆盖；该观察仅限这些真实 tune traces。

## 库默认实现的低效没有被当作硬件瓶颈

Stream 路径在完整页到达后立即计算合法候选的 FP32 distance，只保留候选距离，最后执行 top10；它没有利用未来 query。混合 hit/miss 的随机案例和真实 8-query × 2048-candidate 案例都与 CPU FP64 检查相符。

官方 `cuvs.neighbors.refine` 在此 packed 输入上会构建 IVF-flat 临时结构。其低吞吐和部分自动 cache-size OOM 不能当作不可消除代价；无效运行和源码均保留。补充的专用 fused-distance/top10 采用 persistent fine tensor，避免 CuPy pool 把大块反复拆分；同 tune 子集上达到 **628.08 / 686.84 QPS**，高于 generic-native，仍低于该子集 stream 的 **806.21 / 832.95 QPS**。这是 tune 控制，不是新增全量检验结果；不能把整个 native→stream 差距归因于某一种机制。

逐 batch 时间线也限制了解释：缓存 PQ128 的 native-search host interval 平均约 94.0 ms，地址去重/释放约 8.44 ms，随后供给与消费约 51.6 ms；PQ256-R64 相应为 239.9 / 0.41 / 3.34 ms。arrival-score CUDA event sum 分别约 0.50 / 0.028 ms。重叠阶段的这些数不能直接相加成设备工作量，更不能推出 GPU 必然饱和。

## 已执行的供给干预，而非 HBF 模拟成绩

公共 `VisibleRateStore` 保留真实 host copy、H2D 和有限 staging slots；只有实际提交的 chunk 才能进入虚拟 serial-link service，完成可见性满足 byte-rate deadline，slot 一直持有到正常 GPU 消费完成。这里改变的是人工可见供给端点，没有替换已测时间，也没有声称 HBF 带宽是 1 GB/s。

| 固定端点 | 原生 host-RAM/PCIe 供给 QPS | 人工可见供给上限 1 GB/s QPS | 检验 recall |
|---|---:|---:|---:|
| PQ128/R2048 stream | 804.10 / 819.11（配对重跑） | 204.85 / 205.64 | 0.97221680 |
| PQ256/R32 stream | 505.89 / 505.98 | 482.42 / 481.38 | 0.97285156 |
| PQ256/R64 stream | 原正式约 524.86 平均 | 478.12 / 477.82 | 0.97871094 |

低/高码率的排序因此反转，且保留 R64 后反转仍存在。但是，两个局部 IVF-PQ 点仍必须与更强 resident RaBitQ 和压缩图端点比较。压缩图性能以 root 的最终空卡重测表为准；本文件不引用已被标记为受干扰的 root 旧计时。

低码率 gated run 使用 finite-slot gate 的 floor-duration 版本 `116f967…`，后两个使用 ceil 版本 `e1f657…`。两版源码按 hash 精确归档，未隐藏这一差别。对 640 个 gated chunks 用精确整数 1 GB/s deadline 重新递推，所有 actual grants 均合法；最小余量超过 63 μs。旧内部时长只有个别相差 −1 ns，没有观测到提前可见。详细检查见 `GATE_ROUNDING_AND_TIE_AUDIT.json`。

低码率 unlimited/gated 的 8192 行答案逐 ID 相同。R32 仅 query1217 的末两项 ID 不同；四个相关 base vectors 实测 bitwise identical、FP64 distance 完全相同，每 query 的严格 GT recall 也相同。不能把这个结果写成所有 ordered IDs 都相同。

## 能支持与不能支持的结论

目前支持：在合法信息和完整内存账本下，索引表示、候选量、缓存及供给条件共同改变系统选择；“必须 terminal raw”在当前容量点已被原生 resident 实例否证；库、allocator 和 host mapping 的可消除成本必须先排除。

目前不支持：HBF bank/sense 是真实瓶颈；controller 必须新增能力；HBF 将导致同样反转；或者 HBF+ANNS 方向不能形成论文。10M/8 GiB 约有 859 B/vector，能容纳完整压缩图和高精度 codes；1B/80 GiB 仅约 86 B/vector，不能从前一个点外推相同 residency。新的容量比和真实设备条件仍需另外验证。

这些端点不建立总体最优性，也不是最终 OSDI/VLDB 设计。它们给出需要保留的竞争点和可复现的成本干预，后续设计应先跨过这些参照，而不是先修改 FTL/controller。

## 工件与复现

本地：

- `formal-evidence/endpoints-v2/`：初始完整端点、cache controls、参数冻结、所有答案与时间线。
- `formal-evidence/followup/`：R32、人工供给 gate、persistent-fused 控制、所有答案与时间线。
- `LOCAL_AUDIT.json`：33 个有效案例、3162 个 copy chunks、640 个 gated chunks 的质量/资源/计数/因果核验。
- `gate-source-evidence/`、`GATE_ROUNDING_AND_TIE_AUDIT.json`：精确源码版本及实际 deadline/等距输出检查。
- `rabitq-evidence/`、`ninebit-evidence/`：原生 resident 的源码、冻结、日志、最后 pass IDs、CSV；9-bit 还含 PID/NVML 监控。
- `rabitq-source-provenance/`：默认 metric、完整 headers、source/library hashes。

远端主目录为 `/home/kec23008/hbf-architecture-minimal-2026-11-24/a`。大 index、完整 candidate traces、rank arrays 保留远端，不复制 raw base。所有 runner 拒绝覆盖已有输出。

复用现有索引，在新的输出目录运行低码率人工供给控制：

```bash
ann_root=/home/kec23008/hbf-architecture-minimal-2026-11-24/a
LD_LIBRARY_PATH=/home/kec23008/miniconda3/envs/gpu-anns/lib \
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 NVIDIA_TF32_OVERRIDE=0 \
/home/kec23008/miniconda3/envs/gpu-anns/bin/python "$ann_root/bench_supply.py" \
  --index "$ann_root/shared/pq128-fixed/index.bin" --shared "$ann_root/shared/pq64" \
  --rank "$ann_root/rank128-r2048.npy" --out "$ann_root/reproduce-pq128-cap1" \
  --mode candidate --nprobe 1408 --r 2048 --batch 128 --internal-batch 32 \
  --lut float16 --refine stream --start 512 --count 4096 --repeats 2 \
  --cache-pages -1 --reserve-mib 128 --prefault-host --visible-gbps 1
```

`--visible-gbps 0` 使用实际无限速后端；`--cache-pages 0` 关闭 device cache，host prefault 不变。R32 使用 `shared/pq256-fixed-v2/index.bin`、`followup/rank256-r32-n512.npy`、R32、internal128。复现当前 gate 会使用冻结后的 ceil 版本，不会悄悄重建旧 floor 运行。

复现 RaBitQ9 时创建新运行目录，分别将现有 `rabitq/ninebit/index_b9.bin` 和 `rabitq/inputs` 链接为该目录的 `index_b9.bin`/`inputs`，沿上述同一环境执行绝对路径 `rabitq/rabitq_ninebit test 9 2 1792 128`。首次完整 pass 为 warmup；后两 pass 计时，最后 pass IDs 写入 `test_b9/m2_p1792_B128.i64`。同时启用 `run9.py` 所示 PID/NVML 记录，并在同卡外部 compute PID 出现时将该次计时标为受干扰。
