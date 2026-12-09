# Device-owned paged PQ search: implementation overhead audit

## Scope and frozen comparison

This revision optimizes the existing software paging/controller path, not a calibrated HBF hardware model. A6000 uses GDDR6. EventLab wall-clock service time is not part of this comparison and is never interpreted as hardware latency. The graph and vector backing data remain on the CPU; only eight 4096-byte frames are present on the GPU. There is no full-resident graph shortcut.

Protocol: `calibration/block-pq-device-v1/protocol.json`. Same SIFT1M CAGRA graph, six-record reordered pages, 16-byte resident PQ codes, beam 256, k=0 (reorder + PQ) versus k=1 (target plus nearest unexpanded co-page node). The settings were selected in the preceding development phase, not retuned on these results. Same 96 held-out queries, three interleaved repeats, same A6000 GPU UUID `GPU-474505f8-4b3d-0ba7-65de-8014425baee0`. Both variants must exceed Recall@10 0.99 with difference at most 0.005. This is a matched recall gate, not numerically identical recall.

## What changed and what is preserved

`gpu/block_pq_device.cu` owns approximate score caching, exact score caching, expanded flags, candidate deduplication, sorted beam, frontier selection, PQ ADC, exact output Top-10 and termination. One block processes a dependency batch. GPU sorting uses the original `(distance, logical ID)` total order. Expanded nodes remain in the bounded candidate pool, as in the reference. Only expanded nodes enter final results. Pruned co-page nodes may retain their exact score but do not enter results until expanded.

The host only computes the fixed, rounded int64 PQ LUT, handles physical page misses/LRU replacement, submits a contiguous pinned 4KiB page copy, and reads a small completion/request mailbox. A page is fetched even when its exact score was previously cached. The 8192-node budget and pre-expansion overflow behavior remain unchanged. SIFT distances are integer-valued and exact below the float32 integer limit; the device implementation is restricted to this data domain rather than advertised as a general floating-point ANN engine.

Resident allocations (1M nodes, excluding allocator reserve, CUDA context and optional diagnostic traces): 16 MB PQ codes + 8 MB bidirectional mapping + 17 MB per-node search state + 32 KiB frames + small pool/LUT/query/counters. Debug traces add up to about 34 MB and are disabled in primary timing. Per-query state reset and LUT generation are included in query E2E. Index/page packing and kernel compilation are excluded for both implementations.

## Measured results

| Same-platform implementation | Recall@10 | Mean E2E ms | P95 ms |
|---|---:|---:|---:|
| Original reorder + PQ, k0 | 0.995833 | 222.665 | 234.357 |
| Original pruning, k1 | 0.996875 | 221.786 | 256.500 |
| Device controller reorder + PQ, k0 | 0.995833 | 25.798 | 26.543 |
| Device controller pruning, k1 | 0.996875 | 22.674 | 24.708 |

Each row has 288 measurements. Device migration reduces software E2E by 8.63x for the strong baseline and 9.78x for pruning. The algorithm comparison must use the two optimized rows: k1/k0 mean latency ratio is 0.87893, with paired-query bootstrap 95% interval [0.86528, 0.89279]. This is about 12.1% less software latency, or 1.138x. The old ratio was 0.99605 [0.97529, 1.01623], which did not establish a speedup. Repeats are averaged within query before bootstrapping; this interval does not cover run-to-run hardware/environment variation.

| Per query, unchanged by implementation | k0 | k1 |
|---|---:|---:|
| Node-expansion rounds | 260.156 | 440.125 |
| Dependent batches | 260.156 | 220.063 |
| HBF-labelled page requests | 249.052 | 218.094 |
| Exact node distances | 260.156 | 1202.625 |
| PQ node distances | 4576.906 | 7880.406 |

**Pruning still does not reduce rounds under the user's definition (one expanded node and all its neighbors = one round).** It expands more nodes and computes more distances, while reducing dependent batches and page fetches. That distinction remains true after removing implementation overhead.

## Stage diagnosis

Separate instrumented first-eight-query diagnostic, mean milliseconds per query:

| Exclusive host call-wall interval | Old k0 | Old k1 |
|---|---:|---:|
| CPU control and other residual | 60.84 | 75.04 |
| PQ routing calls | 75.34 | 64.92 |
| Exact distance calls | 80.23 | 49.57 |
| Page handling/copies | 23.24 | 20.59 |
| Adjacency result retrieval | 6.89 | 10.25 |
| LUT creation/upload | 0.30 | 0.30 |

Nested calls are subtracted to avoid double-counting. These are host-call wall intervals, not pure kernel time: PQ and distance intervals include allocation, API submission, copies and synchronization. Instrumented diagnostic queries/timing differ from the primary 96-query estimator. Do not sum a CUDA time and a host waiting time: they overlap.

Device diagnostic CUDA step time totals 18.01 ms (k0) and 15.63 ms (k1); host mailbox wait is 17.06 and 14.85 ms and overlaps the device work. Pinned page staging/enqueue is 3.72/3.22 ms, step event/enqueue instrumentation 4.56/3.80 ms. This identifies remaining per-batch host round trips and single-block sort/work as optimization targets; it does not establish an HBF bandwidth or memory-capacity limit.

## Validation and limits

- 36 synthetic configurations: n=13/61/257, beam=10/32/256, k=0/1/2/5. Complete frontier, candidate ID/order and integer ADC trace compared with the separately implemented CPU reference, plus all counters/results. Covers ties, repeated neighbors, shuffled physical layouts and partial last pages.
- Negative checks reject illegal beam, illegal k and fractional query coordinates; a deliberately changed PQ codebook is detected by differential comparison.
- 192 SIFT query/configuration pairs match CPU results and all counters; first eight held-out queries per variant additionally match full step traces.
- All 1152 primary measured executions match CPU outputs and counters. Measurement guards record GPU inventory and reject foreign processes on the selected GPU. Another workload remained on GPU0, so shared-host/PCIe effects are not ruled out.
- This is differential validation against the frozen search semantics, not a proof of OCP conformance, hardware timing accuracy, or native CAGRA performance equivalence. Existing independent scalar ADC and exact-distance tests are retained.
- Cache reset means the software eight-frame cache is cold. It does not assert cold physical GPU caches. Fit/validation inputs were not changed and no timing parameter was fitted.

Raw primary and diagnostic records and rerun scripts are under `gpu/evidence/block-pq-device-v1/`. GPU acceptance entry point: `scripts/block_pq_device_acceptance.py`. The optional Nsight run is a separate diagnostic, never pooled into primary latency.

## Independent profiler cross-check

Nsight Systems captured query 2500 once per k (0 and 1), separately from primary measurements. With the original **GPU PQ** path, the two queries issued 4804 GPU kernels and 4052 memcpy operations. GPU kernel durations summed to 7.50 ms and actual H2D/D2H copies to 3.67 ms, while CUDA API call durations summed to approximately 145 ms and instrumented outer ranges to 891 ms. Profiler overhead is substantial (outer latency is larger than primary timing), so these figures establish a mechanism diagnosis, not the exact percentage of the original 220 ms attributable to Python.

The device controller issued 494 kernels and 971 copies for the same two queries. Kernel duration summed to 29.67 ms: it now includes candidate sorting, deduplication, visited and frontier work formerly done on the CPU. The outer profiled ranges total 57.68 ms. Thus the improvement is from removing fine-grained host orchestration and transfers, **not evidence that distance arithmetic became faster**. Actual payload transfer duration was small; repeated API and synchronization boundaries were the costly implementation choice.

Use `nsys-old-gpupq*` and `nsys-device*` as the valid profiler pair. The first `nsys-old*` diagnostic inadvertently used CPU PQ; it is preserved and explicitly excluded. This mistake affected only that separate profiler harness, not the 1152 primary measurements (whose old path explicitly constructs `PQ(..., True)`).

Compute Sanitizer memcheck completed all 36 synthetic configurations with **0 errors**. Per-query CPU expected outputs and 16 full held-out traces are retained in the artifact directory. No GitHub CI result is asserted for these manual GPU checks.

The wrapper used for primary timing is preserved as `source/block_pq_device_measured.py`. Final constructor/query guards additionally reject invalid dtypes, shapes and codebook ranges; the CUDA kernel and traversal are unchanged. These guards were added after primary measurement and receive a separate smoke rerun. No additional timing estimate is inferred from that rerun.
