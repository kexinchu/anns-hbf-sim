# Page families：最终原始数据分析

已完成全部 20 个 selected/aux page profiles、100 个 timing runs 和四组 cache-off 对照的离线分析。没有发起搜索、访问远程设备或修改冻结资产。分析输入为 `evidence/final-native-results-v1`；selection SHA256 为 `cda122f5d306607ba59e4284795f2d0563648f5882af76a6f0cf56e1b9303880`。

## 验证范围与结果

- `profile.fbin` 的 32 行与 test 前 32 行逐字节一致；truth 的 ID 区和距离区分别核对前缀一致；`profile_qids.npy == test_qids.npy[:32]`。查询、truth、warmup、qids SHA 对 selection 冻结值通过。
- 所有 20 profiles 均以对应 block1 timing 和显式 prefix 模式核对：640 条 query、每种输出 6,400 个值，ID 与 FP32 distance 完全一致。每个 profile 的 method/L/W/nav/memL/use_ratio/cache/threads/CPU/index/binary 均与 timing 配置一致。
- 每个 cached profile 使用解包的精确 `page_offsets.bin`，验证 metadata、rank SHA 与冻结 fingerprints，再据实际 rank prefix 重建 hits；全部 640 query、4,875 个 wave 的 logical pages、实际 submissions/completions、cache hits、physical miss batches 与原生 CSV 一致。包括 node-cache cases 在内，全部有独立 physical counters；本轮无需用 logical bytes 代替缺失 physical counters。
- 100 个 timing runs 共 102,400 次查询计数完成复核；全部 120 个 page timing/profile runs 的 runner `asset_verification_pass` 有效。20 个配置在各自五轮的完整 ID/distance 输出均逐字节相同。
- 四组 cached/off 在五轮中共有 20,480 条配对 query，逐字节核验每种输出各 204,800 个值。另有 128 条 profile 配对 query，每种输出各 1,280 个值一致。所有五轮的逐 query logical requests/waves/comparisons/cache-node counts 一致；profile 中每个 query/wave 的请求地址多重集合一致。改变的是普通 reader cache 服务位置，不是结果、候选工作或逻辑搜索波次。

证据：[AUDIT.json](AUDIT.json)、[输入前缀](INPUT_PREFIX_AUDIT.json)、[补充全量一致性](ADDITIONAL_PARITY_AUDIT.json)、[cached/off 原始核验](CACHE_OFF_AUDIT.json)。初次 parser 把 truth 当成单矩阵、把 node adapter 未导出的 summary 字段当成必备字段，已修正为读取真实 truth 双区布局和原生计数。未完成的本地分析残片保留在旁边 `pagesearch.partial-parser-attempt1/`；它不是失败的原生实验，不进入任何结论。

## T8 / 512 MiB 的实际请求与波次

下表为全部 test1024 的每 query 均值。每个值在五轮完全相同，因此其跨轮 min/max 均等于该均值；完整五轮记录在 [ALL_TIMING_BLOCKS.csv](ALL_TIMING_BLOCKS.csv)。所有四个配置均使用 nav10 + 60,000 个静态页缓存。recall 是实测值，目标相同不意味着跨家族 recall 完全相等。

| 家族 / 目标 | key | 实测 recall | logical bytes | 实际提交并完成 bytes | logical waves | 有 miss 的 waves |
|---|---|---:|---:|---:|---:|---:|
| Starling / .95 | 824d02eb0a6f1d8f | .95683594 | 140,328 | 64,796 | 3.294922 | 3.010742 |
| Starling / .99 | c126ca4f99262c8b | .99501953 | 230,844 | 119,836 | 4.386719 | 4.160156 |
| Octopus / .95 | be7fc70118f7f265 | .97148438 | 111,084 | 61,144 | 9.427734 | 7.648438 |
| Octopus / .99 | 2bc456b42c8fa073 | .99482422 | 209,716 | 116,160 | 11.402344 | 9.647461 |

全 20 配置的 logical/physical bytes、logical/miss waves 均在五轮中保持不变；不是只报告四个有利配置。完整均值/min/max 及五个观测值在 [ALL_CASES.json](ALL_CASES.json)，扁平表在 [ALL_CASES.csv](ALL_CASES.csv)，上述四个 cell 的完整记录在 [T8_512_CELLS.json](T8_512_CELLS.json)。

512 MiB / T8 / .99 下，Starling/Octopus 的观测 median QPS 比值为 **1.16184**，但枚举全部 5^5 个 paired-block bootstrap 抽样得到 95% interval **[1.08926, 1.31810]**。下界没有超过冻结的 1.10 门槛。只能说观测中位数相差约 16.2%，**不能宣称已获得重复支持的至少 10% 性能优势**。其更多 logical bytes、更少原生 waves 是观测到的取舍，不构成已证明的瓶颈因果关系。独立复算见 [STARLING_OCTOPUS_512_T8_99.json](STARLING_OCTOPUS_512_T8_99.json)。

## 同设置 .99 cache-off 对照

| 家族 / 预算 | 实际 bytes 降幅 | 有 miss 波次降幅 | 五轮 cached/off QPS 比值范围 | profile32 wait：off → cached，μs/query |
|---|---:|---:|---:|---:|
| Starling / 256 MiB | 34.64% | 16.54% | 1.435–1.485 | 3188.32 → 1818.26 |
| Starling / 512 MiB | 48.09% | 5.16% | 1.650–1.762 | 2365.06 → 1396.53 |
| Octopus / 256 MiB | 19.52% | 9.41% | 1.159–1.243 | 2969.83 → 2519.32 |
| Octopus / 512 MiB | 44.61% | 15.39% | 1.531–1.755 | 2501.99 → 1818.15 |

512 MiB Starling off 的 230,844 bytes 和 4.386719 miss waves 变为 cached 的 119,836 bytes 和 4.160156 miss waves；Octopus off 的 209,716 bytes 和 11.402344 miss waves 变为 116,160 bytes 和 9.647461 miss waves。缓存明显减少流量，但多数逻辑波次仍有至少一个 miss。**波次数没有按 bytes 同比例下降不表示缓存无效，也不构成不可消除的依赖下界。** 每波 miss 数、完成时间、host work 和等待都可能变化。

QPS 比值这里只是五轮描述统计；本报告没有另行选择配置或变更显著性规则。五个 test block 的 anchor post/pre 分别为 .99124、1.00604、1.01480、.97857、1.05142，均未触发已冻结的对称 15% 标志。最终 ≥10% 判定仍由统一分析执行 paired bootstrap、资格/预算及外部负载审计，不能从这些 anchor 独自证明没有其他干扰。

## Host 阶段：只对应 profile32

以下时间不是 test1024 的阶段分布估计，也不是隔离后的设备服务时间。每个 query/wave 的四个 timestamp 从重复的 per-page rows 中去重，只计一次。`wait = wait_end − compute_end`；计算区间为 `compute_end − submit_end`。

| 家族 / 目标，T8/512 | submit μs | post-submit compute span μs | wait μs | traced waves 外 μs | wrapper μs | wait / wrapper 总和 |
|---|---:|---:|---:|---:|---:|---:|
| Starling / .95 | 66.53 | 417.19 | 752.24 | 480.70 | 1716.66 | 43.82% |
| Starling / .99 | 110.43 | 672.00 | 1396.53 | 670.39 | 2849.35 | 49.01% |
| Octopus / .95 | 127.63 | 448.36 | 1089.28 | 596.76 | 2262.04 | 48.15% |
| Octopus / .99 | 255.04 | 924.90 | 1818.15 | 929.09 | 3927.19 | 46.30% |

全部 20 profiles 的 `native_io_us` 均为 0，但时间戳给出显著非零等待。这是原生统计字段没有提供有效 wait 测量，不能用其零值推断 I/O 不构成开销。应使用这里核对后的 host call interval。

`submit` 包含 cache lookup/copy、准备和 aio 提交；post-submit span 包含上一波 page mates/node-cache work 以及线程调度，并非 on-core CPU 时间。Miss-wave 上的该 span 只表示潜在重叠机会，不等于实际 device/CPU overlap。Wait 包含 syscall/调度/内核/设备完成影响，无法分离 device service 与 queueing。缺少 query-begin 标记，因此初次 I/O 前 navigation 单独耗时仍未测；wrapper 减去 traced spans 的差值只称未分类时间，不能全部归入 navigation。

逻辑 waves 是实现的搜索批次，有 miss 的 waves 是其中实际提交存储请求的子集；两者都不是完整 semantic DAG depth。不能跨 Starling/C5 直接按 wave 数宣布因果依赖更深，不能将并发 query 的 wait 之和与 batch wall time 比例混用。

## 对本轮结论的约束

普通完整页缓存在保持全部返回结果和搜索工作一致的条件下，确实消除了可观的存储流量；因此不能用 cache-off 的读取量继续主张这部分开销必须交给 HBF controller/FTL。缓存后仍有约 3–10 个含 miss 的原生波次，以及 profile 中约 44–49% 的 host wait span，但这些数值没有证明不可消除的 first-touch dependency、GPU 瓶颈或物理 HBF sense/bank 限制。当前证据支持一个具体的普通软件优化和剩余 host 时间分解，不支持跨硬件的瓶颈归因。

## 复现

在原始解包目录保持不变时，使用一个不存在的分析输出目录：

```sh
python3 pagesearch/analyze_final_page_cases.py \
  --evidence evidence/final-native-results-v1 \
  --output final-analysis-v1/pagesearch-reproduction
```

脚本只读取文件。每个 key 子目录包含 `per_query.csv`、`per_wave.csv`、`summary.json`；输入与分析脚本 SHA 随结果保存。补充一致性 JSON 记录全五轮输出和相同搜索工作核验，不参与性能参数选择。
