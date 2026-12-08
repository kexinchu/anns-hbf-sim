# Strengthened GPU baselines: coalescing, fused top-k, list GEMM

All experiments and statistics ran remotely on cloudsys02 GPU1 (RTX A6000); local files are source and copied evidence. GPU1 was not shared with another GPU context during these runs. Clocks were not locked. This is baseline engineering, not a novelty claim or a demonstrated strongest implementation across all existing work.

## Frozen rerank comparison

T2I 10M, D=200, IVF4096/PQ40, nprobe=256, frozen R=1024 native candidates, 1024 held-out queries. Same candidate values/order within each format. Inner product, FP32 accumulation. B=1,32,128 tested. Recall@10: FP32 0.96259765625; BF16 0.95703125. Fraction of queries with recall >=0.9: FP32 0.9208984375; BF16 0.919921875. All tested variants preserve these values. FP8 is excluded because the earlier unscaled representation failed the quality gate.

B=128 BF16:

| Implementation | Dot only (us) | Useful dot TFLOP/s | Dot + top-10 device graph (us) |
|---|---:|---:|---:|
| Scalar AoS + CUB selector | 241.145 | 0.2174 | 266.404 |
| Warp-cooperative coalesced AoS + CUB selector | 77.547 | 0.6761 | 101.141 |
| Scalar SoA + CUB selector | 78.311 | 0.6695 | 101.396 |
| One CTA/query fused distance + top-10 | — | — | 189.267 |
| Tiled fused distance + top-10, best tested tile=256, then merge | — | — | 134.834 |

SoA's device graph excludes layout conversion; host-path timing includes it. The coalesced AoS kernel avoids that conversion. The original 0.170 TFLOP/s figure came from a different earlier generic kernel/timing run; use 0.2174 -> 0.6761 for this same-run comparison. Fusion was tested, not presumed beneficial.

Nsight Compute on the actual B128 BF16 payload reports scalar vs warp DRAM throughput 336.8 vs 661.6 GB/s; profiler durations 235.2 vs 83.3 us. Warp active occupancy metric 88.45%, vs 25.45% for the one-CTA fused kernel. Profiler replay times are not ordinary benchmark times; SM throughput is not FP32 utilization.

Host-payload -> result-ID wall time includes CPU pinned staging, H2D, optional transpose, dot, top-k, D2H and ID mapping. Mean across three rotated repetitions of all queries: scalar+CuPy 7.891 ms/B128; scalar+CUB 6.516 ms; warp+CUB 6.382 ms. Thus after fixing the selector, the large dot-kernel improvement changes this service slice by only ~2%. These are not full ANNS end-to-end times: candidate generation and storage reads are excluded. CuPy argpartition performs a host-synchronizing bounds check and was not graph-capturable; its resident host-wall time must not be compared directly to device-graph timing.

Native cuVS 26.02 refine FP32 was also tested and quality checked. This API does not accept BF16. Its measured event interval includes host/API submission effects (~14.57 ms/B128); this anomalous result is not used to claim that the custom implementation beats the best native GPU refine kernel. It needs separate diagnosis.

## Same-list FP32 full-scan comparison

This is a distinct workload from final rerank. All methods use the original IVF list membership, CPU-quantizer reconstructed routes (256/query), raw FP32 vectors and the same local/final selection semantics. These routes are not a trace of GPU-internal coarse routing. TF32 disabled. All 1024 queries tested; top-10 sets agree between coalesced scan, list GEMM and bucketed GEMM. Recall@10=0.9943359375; fraction >=0.9 =0.990234375.

| Method | B128 device ms/batch | B1024 device ms/batch | B128 useful TFLOP/s | B1024 useful TFLOP/s |
|---|---:|---:|---:|---:|
| Coalesced scan + local fused selection + merge | 85.372 | 681.931 | 0.346 | 0.347 |
| Per-list cuBLAS SGEMM + selection + merge | 94.234 | 170.573 | 0.314 | 1.387 |
| Shape-bucketed pointer-batched SGEMM + selection + merge | 32.686 | 118.119 | 0.905 | 2.002 |

Graph replay device intervals exclude grouping/setup; ordinary bucketed wall intervals are 32.958/118.460 ms. The buckets pad query counts to powers of two and list lengths to multiples of512, explicitly mask padding during selection, and use ~99-100 buckets. Padding expands arithmetic by 1.501x/1.589x; executed throughput is1.358/3.182 TFLOP/s. Do not report executed throughput as useful ANN work. Materialized scores occupy ~0.44 GB/B128 and3.76 GB/B1024. Allocated live GPU memory ~8.6/12.3 GB; all full-list implementations fit a common32 GiB budget. The rerank experiment has a separate, much smaller representation and is not a matched-memory comparison with full-list raw scans.

The Python grouping prototype costs ~445 ms/B128 and3.50 s/B1024, plus metadata setup58/282 ms. These costs are measured and not hidden: this is not yet a fast online full-list search implementation. A production baseline needs GPU grouping/preallocation or justified amortization; offline graph replay alone is insufficient.

Isolated warmed graph stages (first B128 batch; full B1024 batch), diagnostic and not additive end-to-end times:

| Stage | B128 ms | B1024 ms |
|---|---:|---:|
| Query packing | 0.188 | 0.648 |
| Batched SGEMM | 21.737 | 33.907 |
| Tile-local radix-sort selection | 12.072 | 83.892 |
| Final merge | 0.262 | 1.289 |

The list path demonstrably benefits from reuse, but its selection and materialization cost is substantial. Full radix sort is not a proven optimal top-k implementation; a direct top10 reduction control is recorded separately below.

## What remains established versus unresolved

- Low-reuse final rerank is predominantly a memory-traffic problem after coalescing. The prior measured useful reuse1.016 at B128 implies a conditional ideal BF16 DRAM roof~0.780 useful TFLOP/s at rated768 GB/s, ignoring all other traffic. The achieved0.676 is already close to that roof. This does not constrain cache-resident workloads or formulations with more useful reuse.
- List aggregation creates reuse, but small/ragged matrix shapes, padding and selection obstruct translating it to useful search throughput. The batch1024 result has much better reuse but also more score output and selection. Improving only SGEMM cannot remove these costs.
- Large dense FP32 GEMM previously measured26.422 TFLOP/s on this card. Rated38.7 is not an achievable target for every kernel. Increasing useless pair computations or padding to raise executed FLOP/s is not an optimization objective.
- GEMM-epilogue selection and native GPU grouping are still baseline gaps here. Ordinary fused scan and tiled rerank fusion have been implemented, but selection inside the SGEMM epilogue has not. Do not label the remaining gap a new research problem until that compatible baseline, a stronger selection implementation and compressed-domain alternatives such as IVF-RaBitQ are compared at matched recall/memory/latency.
- No physical HBF was measured. These experiments do not demonstrate a bottleneck switching back to HBF or an HBF end-to-end speedup.

## Evidence and reproduction

Remote directory: `/home/kec23008/hbf-gpu-strong-kernels-2026-11-19`.
Python: `/home/kec23008/miniconda3/envs/gpu-anns/bin/python`.
Use `CUDA_VISIBLE_DEVICES=1 NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=8` for list scripts, and1 BLAS thread for rerank. All scripts read pre-existing remote data; do not run them locally.

`rerank.json`, `dot_only.json`, `tiled_native.json`, `list_gemm.json`, `bucketed.json`, `bucketed_stages.json` preserve timings and quality. `profile.ncu-rep`, `profile-details.txt`, `profile-raw.csv` preserve profiler evidence. Failed compiler/capture attempts are preserved in remote logs. CCCL optional FP8/FP6/FP4 support is disabled to work around CUDA header-version mismatch; tested FP32/BF16 kernels do not use these types.

## Direct top-10 control: the apparent selection bottleneck was largely baseline overhead

A second local selector replaces full radix sort with ten block reductions on deterministic score/index keys, retaining four scores per thread in registers. This is an ordinary baseline optimization. First-run B1024, all1024 queries: graph52.813 ms, useful4.478 TFLOP/s, padding-inclusive7.117 TFLOP/s. Top-10 sets still match the coalesced full-list scan exactly; quality is unchanged. Isolated GEMM33.905 ms, selection17.092 ms, final merge1.299 ms, query packing0.648 ms. The earlier~84 ms selection time is therefore not an intrinsic ANNS lower bound. First B128 batch: graph24.669 ms vs33.340 ms with radix sort; useful1.223 TFLOP/s. Full B128 validation is stored in `bucketed_reduce.json`.

The remaining GEMM stage corresponds to roughly7 useful TFLOP/s and11 padding-inclusive TFLOP/s, rather than38.7. Short reduction dimension200 and small/ragged query groups are plausible limitations, but this run has no GEMM hardware-counter attribution to prove the dominant one. Padding consumes~59% additional arithmetic at B1024. Local selection still costs~17 ms, and materializing3.76 GB of scores remains avoidable in principle with a stronger fused GEMM epilogue. These remain baseline optimization targets, not established research novelty.

Completed full-query rerun (`bucketed_reduce.json`,9 rows): B128 mean24.342 ms device /24.531 ms ordinary wall, useful1.215 TFLOP/s; B1024 device53.133 ms /52.580 ms ordinary wall, useful4.451 TFLOP/s, padding-inclusive7.075 TFLOP/s. Every batch has100% top-10 set agreement with the scan reference. These are the preferred final numbers; the first-run stage decomposition above explains the behavior but is from a separate diagnostic run.
