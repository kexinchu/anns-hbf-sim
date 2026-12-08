# DiskANN/Vamana on modeled HBF: A6000 results

2026-11-23. All building, experiments, numerical analysis and plotting executed on cloudsys02, RTX A6000 GPU 1. No physical HBF device was used.

## Answer

This configuration does **not reproduce a small-batch HBF-bandwidth bottleneck that rapidly switches to GPU floating-point compute**. It exposes a different combination: dependent graph expansion, device-memory-heavy PQ/frontier processing, and the host/device supply/control path. The 3 TB/s bandwidth-only service component is tiny at every tested batch. This is evidence about the tested graph and native implementations, not proof that graph ANNS can never exhibit a crossover.

The implementation is a native cuVS-built Vamana graph in DiskANN page format, searched using original GustANN GPU query kernels. Stock DiskANN's CPU search is not mislabeled as GPU search. Baseline sources: [GustANN](https://github.com/thustorage/GustANN), [BANG](https://github.com/karthik86248/BANG-Billion-Scale-ANN), [cuVS Vamana](https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/vamana).

## Fixed conditions and quality

- LAION10M, 10,004,480 vectors, 512-dimensional FP32; approximately normalized but evaluated with freshly computed exact raw squared-L2 ground truth.
- Vamana R=64, fixed medoid, no extra navigation graph. Canonical adjacency removes repeated neighbor IDs without changing the simple graph's edge set.
- Native 256-byte PQ, L=768. PQ memory is about 2.56 GB, separate from the raw-vector budget.
- L chosen on queries 0:512 with a one-sided 95% normal recall lower bound >=0.96. Test queries 512:4608 never used to select L.
- All 21 full test configurations (7 batches x single-context / four-context / four-context staging) return identical top-10 IDs, recall@10=0.9693115. One warmup, two timed repetitions; startup index loading excluded, search completion/output included.
- C4 has B/4 queries per context, four contexts, one host worker: total active query window stays B. It is a throughput window, not B queries per context.
- C++ drivers call original library APIs directly; Python orchestrates processes outside the timed region.

The raw corpus is 20.49 GB: larger than the imposed 8 GiB budget, but smaller than the physical 48 GiB GPU. This is a budget-constrained external-store experiment, not proof of physically exceeding A6000 capacity. It also uses a different corpus from the preceding BIGANN1B IVF experiment; absolute cross-algorithm speedup comparisons would be invalid.

## Measured retrieval and modeled HBF

The strongest tested native variant is the default zero-copy path with four contexts. The first numerical column is measured host-memory-backed retrieval through PCIe, including GPU work and host control. It is NOT measured HBF retrieval. The per-window value is total time for 4096 queries divided by 4096/B, not individual-query latency or an isolated four-context cohort latency.

| Total window B | Measured C4 full 4096 queries (ms) | Amortized ms per B queries | Modeled new cold pages per B, mean | Cold bytes / 3 TB/s (ms per B) |
|---:|---:|---:|---:|---:|
| 64 | 5641.195 | 88.144 | 28,383 | 0.0388 |
| 128 | 4053.980 | 126.687 | 56,764 | 0.0775 |
| 256 | 3573.665 | 223.354 | 113,528 | 0.1550 |
| 512 | 3610.785 | 451.348 | 227,004 | 0.3099 |
| 1024 | 3004.780 | 751.195 | 453,922 | 0.6198 |
| 2048 | 3075.000 | 1537.500 | 906,684 | 1.2379 |
| 4096 | 3009.535 | 3009.535 | 1,812,145 | 2.4742 |

Page/cache replay uses the independently recorded C1 request waves, not a measured C4 cache implementation. The cache is bounded to 8 GiB including metadata/staging/reserve: 7.5 GiB packed-node payload, 128 MiB metadata, 128 MiB staging, 256 MiB reserve. Graph-BFS seed independent of queries, LRU replacement, same initial seed per B. See README for insertion/coalescing assumptions. The measured native paths do not implement this GPU hot-page cache; their raw working buffers fit under the budget. **Cache traffic savings are modeled, not measured end-to-end savings.**

All batches issue 3,174,938 logical node-page requests for the same 4096 queries, or 775.13/query. Increasing B=64 to 4096 only reduces modeled total cold pages from 1,816,486 to 1,812,145: **0.239%**. This workload does not show the strong cross-query page reuse needed to keep HBF traffic nearly constant as B grows. Even charging every within-wave unique page as cold gives only 0.0677 ms at B64 and 4.3194 ms at B4096 at 3 TB/s.

These bandwidth values exclude page latency, bank conflicts and finite concurrency. They are not HBF end-to-end times or NAND sense counts.

## Dependencies are essential

C1 has about 851 to 1291 total supply waves per batch as B grows; 832 to 1200 waves contain cold reads in the cache replay. Larger batches include longer-tail queries. One next-node request per active query leaves sequential dependencies.

For an assumed per-wave page latency tau, the optimistic serial-context read service model is sum over waves of max(cold_bytes/3e12, tau), with unlimited within-wave concurrency. At tau=5 us, B64/B4096 require 4.16/6.00 ms respectively, instead of bandwidth-only 0.039/2.474 ms. At tau=10 us they require 8.32/12.00 ms. These are sensitivity inputs, not measured HBF latency. Finite outstanding requests and bank skew can increase them; cross-context overlap can reduce queue makespan. No claim of real-device crossover follows from 3 TB/s alone.

## Profiling: GPU time is not all arithmetic

Default GustANN passes CUDA-registered host pages directly to its GPU kernels. Kernel duration includes PCIe zero-copy reads. A tiny memcpy-engine total is not evidence of free page movement. To isolate this, a separate build enables the library's existing COPY_DATA path, using native copy_page and unchanged subsequent device-local graph kernels.

Staging preserved every result but lost end-to-end at all seven B values. At B4096, zero-copy C4 takes 3009.535 ms; staging C4 takes 4191.900 ms. Do not report an isolated distance-kernel improvement as a retrieval speedup.

Valid Nsight Systems staging profiles, two repetitions of the representative first B test queries:

| B | Profiled wall (ms) | Device-local graph kernel interval union (ms) | copy_page interval union (ms) | CUDA memcpy interval union (ms) |
|---:|---:|---:|---:|---:|
| 64 | 208.012 | 140.203 | 51.692 | 5.421 |
| 4096 | 3836.315 | 1226.000 | 357.493 | 41.591 |

Concurrent intervals overlap; do not add these columns. Profiling changes execution timing, particularly at small B, and these prefix profiles are not the uninstrumented amortized table above. Device-local kernels still include GPU memory and integer/control work. In the valid default C4/B4096 profile, wall time is 3558.490 ms and kernel interval union is 1434.111 ms. The remaining time is outside recorded device work, not automatically CPU arithmetic or physical HBF waiting.

One Nsight Compute replay sample of the device-staged merge_data_kernel, at total B4096/C4 (1024 blocks), after skipping 64 matching launches:

- DRAM throughput: 64.83% of sustained peak.
- SM throughput: 6.16%.
- Active warps: 20.04%.
- Issue active: 5.23%.
- Long-scoreboard stalls per active warp: 65.13%.

This sample supports a device-memory/dependency explanation for PQ lookup and frontier merge, not FP32 throughput saturation. It is not a whole-run average, nor a measured TFLOP/s result. The 38-TFLOP/s dense-FMA peak is therefore an inappropriate sole target for this phase.

An old Nsight event-order bug produced incomplete C4/B4096 captures. They are invalid and retained remotely. Increasing CUDA trace flush interval to 10000 ms produced a complete capture, checked for no error markers and exactly 2*C init_search kernels. Only the corrected report is used here. Earlier generated partial-profile summaries are superseded.

## What remains unproven

No physical HBF, bank/sense calibration, implemented 8 GiB hot-page cache, or same-corpus IVF-vs-graph comparison is claimed. BANG's preliminary PQ256/L512 recall was 0.959375; it did not meet the 0.96 gate, and extending its original kernel beyond L512 requires more than a parameter change. GustANN is a capable existing GPU graph baseline, but this is not an exhaustive optimum over graph construction, representations, navigation indexes, or every GPU graph system.

The next discriminating experiment is fixed-recall **beam/expansion width versus dependency depth**, with the same total in-flight query and memory budgets, and a calibrated page-latency/concurrency envelope. The hypothesized transition should be stated as dependent-read latency/parallelism versus device-memory/frontier processing and control cost, not assumed to be HBF bandwidth versus dense floating-point compute.

## Artifacts

Remote directory: `/home/kec23008/hbf-diskann-2026-11-23`.

- `graph_summary.json/csv`, `pipeline_summary.json`, `staging_summary.json`: page model and uninstrumented results.
- `final_selected.json`, `final_tune.json`, `final_test_quality.json`: selection and independent quality gates.
- `profile_summary.json`, `profile_stage_summary.json`, `ncu_stage_metrics.csv`: validated profiles and sampled counters.
- `profile_*.nsys-rep`: open in NVIDIA Nsight Systems; kernel and host API timelines.
- `profile_*.trace.json.gz`: exported complete kernel/copy/CUDA-API timelines, importable into Perfetto.
- `ncu_stage_merge_B4096.ncu-rep`: open in NVIDIA Nsight Compute.
- `result_tables.md`, `graph_bottleneck.png`: generated remotely.
- Raw IDs, distances, page waves, logs, graph, PQ files, invalid runs and hashes retained remotely.
