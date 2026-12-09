# C experiment evidence and boundaries

This directory implements two distinct interventions on the common LAION10M
FP32 squared-L2 / IVF4096 partition. They are not HBF hardware measurements.

* `bench.py --mode block`: full-route-page prefetch concurrent with the same
  native global PQ search. Three bounded staging slots block when full until
  candidates are known. This is a narrow materialization ablation, not the
  strongest arrival-driven C design. `--mode candidate` is its counterpart.
* `raw_bench.py`: route, transfer each unique complete row-major 4-KiB payload
  page, and score arriving chunks immediately. Native cuVS filtered brute-force
  and explicit FP32 cuBLAS SGEMM plus hierarchical top-10 are alternatives.
  It does not retain or execute PQ. Full-page cache, staging, page maps, routing
  metadata and transient buffers all count against 8 GiB. TF32 is disabled.

Primary workload has at most 128 ready queries; the next batch is unavailable
until the current batch finishes. Batch-arrival waiting is not measured.
The data payload begins after the fbin's 8-byte header. A logical page contains
two complete 512-D FP32 vectors. A routed list is **not** a contiguous raw page
range; the page union is constructed from actual global vector IDs.

## Completed initial checks

`evidence/smoke-raw-v2/result.json`: real cache/full-page staging on a fixed
8,192-page subset, eight queries. Both native and SGEMM top-10 IDs exactly match
independent FP64 scores; maximum distance error is below 3.84e-7. This is a
correctness check, not full-corpus recall or throughput.

`evidence/direct128-native-v1/`: initial full-corpus native run, queries512:640,
nprobe1280 chosen from tune0:512 coverage. Recall@10=.9671875, 7.612879 seconds
per 128-query window. It requests4,905,297 pages, hits1,810,251 cached pages,
and actually transfers12,677,308,416 bytes. This **initial implementation is
not the final strong host baseline**: NumPy single-producer gather totals
6.843 seconds. It is retained to expose implementation overhead.

Its1,255,756,032 dense query-vector pairs versus355,381,930 routed legal pairs
are derived from actual routes and layout. The3.53x ratio is extra pair work,
not GEMM padding. Within-window page sharing is measured; future queries are
not used.

CUDA event intervals across Python/native API calls can include host launch
gaps. They are not equivalent to active GPU kernel time. In the initial run,
copy intervals sum517.8ms and scan intervals sum1,358.2ms; neither establishes
an irreducible GPU or HBF bottleneck.

## Software failures and ongoing replacement

The initial SGEMM large-B128 attempts failed with
`CUBLAS_STATUS_NOT_INITIALIZED`; the small-B8 correctness run passed. A fresh
process reproducer is `failure_load_order.py`. Merely setting
`LD_LIBRARY_PATH` to the conda libraries, or pip-cuBLAS plus conda libraries,
did not eliminate the failure. Prewarming a large CuPy SGEMM before importing
cuVS worked in the minimal reproducer. Dynamic-library paths are recorded in
the new endpoint config. The precise underlying library cause is not proven.
The failed runs are not throughput measurements.

`page_store.py` remains the frozen legacy implementation. `page_store_v2.py`
uses the shared, independently checked6-worker full-page memcpy gather.
`raw_bench.py` also uses a reuse pool backed by the same RMM cap; all reserved
pool blocks remain counted.

The replacements have completed the same128-query pilot:

| Endpoint | Window seconds | Service QPS | Recall@10 | Allocator peak bytes |
|---|---:|---:|---:|---:|
| Native BF, v2 host/pool |1.516897|84.3828|.9671875|8,024,189,952|
| Explicit SGEMM, v3 host/pool |1.163354|110.0267|.9671875|8,035,085,824|

Both actually transfer the same12.677GB; CUDA allocation remains below8GiB.
The SGEMM run records0.455s host gather,0.511s summed copy intervals,0.253s
summed scan intervals and21.8ms route/planning. These intervals overlap and
must not be added as an end-to-end time. Kernel selection matters: the default
native filtered BF was slower than the explicit SGEMM implementation.

A subsequent source revision removes per-chunk CPU synchronization used only
to read timing events, and writes detailed logs after each full pass. The
bounded page slots still wait for GPU completion before reuse. That revision
needs its own correctness comparison and full4096-query measurement; do not
attribute the128-query pilot numbers to it.

Actual HBF service, bank/sense
events, and an end-to-end HBF throughput claim remain unavailable.
