# Graph A/B/C executable correctness and closed-loop runner

These are actual LAION10M algorithms with a conditional HBF service model. They
are **not** a reproduction of optimized native CAGRA, Starling, AiSAQ, BANG or
OctEx, and their CuPy orchestration timings cannot establish intrinsic GPU limits.
The parent's `execution/shared/native_cagra.py` supplies the resident native
CAGRA comparison. This directory changes no old experiment files or large index.

## Algorithms and placement

* A is a **graph-routed region scan hybrid**. Native cuVS CAGRA on the existing
  4,096 FP32 centroids produces up to 1,024 seeds; for the qualified 1,408-probe
  setting, an explicit resident-centroid-graph expansion and real L2 scoring
  select the regions. A bounded stream of their original
  DiskANN PQ256 codes is scored with a GPU lookup kernel and top-R reduction.
  The final R original vectors undergo exact FP32 squared-L2 reranking. Native
  exact FP32 centroid GEMM+sort is the paired `--a-router centroid` control, with the
  same partition, representation, probes and downstream code. All region
  addresses are legally known after routing; subsequent tiles are admission
  choices, not new algorithm dependencies.
* B preserves the original R64 Vamana graph. It fetches a region's codes and
  all degree/neighbor rows as one package, including every cross-region edge.
  It advances a bounded number of local steps, retaining the global frontier
  and unscored external IDs. Actual external code reads then supply their
  scores. Local progress changes candidate order; equal quality must be
  measured and equal traversal to C is not assumed.
* C chooses top-w unexpanded frontier nodes, reads their adjacency, then reads
  newly discovered codes. Scoring and bounded frontier merge determine the
  next wave. Nonresident codes are never used for free. After lazy caching,
  requests that hit the actual GPU cache bypass modeled I/O and incur a real
  GPU gather instead.

HBM contains the small routing metadata, original-node/region directories,
query bitmaps/frontier, codebook, workspaces and the explicitly allocated cache.
The logical HBF has disjoint packed raw, region-ordered PQ, and region-ordered
degree+R64 arenas. The common declared layout occupies **25,651,486,720 bytes**,
below twice the original FP32 corpus. A never reads or needs the full-vector
adjacency arena; its actually used raw+PQ arenas total **23,050,321,920 bytes**.
The summary retains the conservative common declared layout, and the distinction
must be preserved when comparing storage needs. The old 4 KiB/node host file is only a read-only functional backing;
it is not the modeled layout. No new full corpus or graph copy is made.

## Conventional cache and delivery controls

`--payload-cache lazy` is the default at 8 GiB. A allocates PQ slots; B/C allocate
PQ and adjacency slots. GPU validity maps start false. Allocating an array does
not make its contents usable. Each actual miss is submitted only after current
algorithm state produces its ID. Same-barrier exact kind/ID duplicates fetch
one payload, which is really uploaded once, scattered into the GPU cache, and
gathered for individual queries. Scatter/gather CUDA events are counted.
Cache and model bank state survive windows within one run. Each independent
process repetition begins cold. `--payload-cache off` remains a diagnostic;
it still shares same-barrier physical payloads. There is no cross-window raw
vector cache, so this is not the strongest possible cache policy.

All CuPy and native cuVS allocations share an RMM limiter/statistics resource.
CuPy allocator reserves remain charged. The 64 MiB modeled receiver is charged
separately. Pending destination bytes are charged until real GPU allocations
materialize them, then actual RMM accounting takes over. A fixed 64 MiB pinned
host buffer supplies larger payloads in chunks. The total logical budget is
8 GiB, including these allocations; overflow aborts instead of silently changing
the ready-query count. No free CPU navigation frontier exists.

## Interface, timing, and evidence boundary

`Engine.query()` is a generator: yield an actual `Read`, then receive only its
payload. B's `region` read is one same-known-time code+adjacency package.
`run_window()` advances all ready queries to their next read before issuing the
window's union. GPU phases use one real stream. This first runner is a serial
window-barrier implementation; it does not claim an optimal asynchronous pipeline.

`cache_classification` separately records original `address_known_ps`, GPU cache
`miss_decision_ready_ps`, and subsequent submission. The model's union group uses
the latest original known time within that group, a conservative shared label;
per-query earlier knowledge remains logged and must not be erased in analysis.

Reported values are separate: actual host wall time, actual functional PCIe H2D,
actual CUDA-event phase intervals, and L3/P3 conditional model clocks. The final
immutable `revisions/formal-v5` separately measures functional D2H feedback; all
explicit `Engine.host()` bridges are outside compute phases and both main clocks.
CUDA-event
intervals include Python launch gaps, not just GPU active time. `ANN_CUDA_PROFILE=1`
captures one actual window after training-only JIT warmup. NVTX ranges distinguish
`GRAPH_COMPUTE:<phase>` from `GRAPH_FUNCTIONAL_H2D` and `GRAPH_FUNCTIONAL_D2H`; use Nsight kernel union to
separate implementation idle time from active GPU kernels. No HBF sleep is used.

`--full-events` saves every L3/P3 event in the first actual ready window as gzip
JSONL. It is intentionally optional because complete event logging is expensive.
Without it, the complete algorithm/read/GPU timeline remains, but model event
memory holds only a bounded prefix. The source/GT/router hashes are saved. Output
directories must be new, preventing silent overwrites.

## Checks and current qualification

`check_cpu.py` independently checks PQ scoring against reconstructed FP64
quantized vectors, exact expected answers when the full graph is reachable,
and a limited-beam C traversal against a separate Python scalar/list reference.
`check_cache.py` checks A/B/C cold fills, warm metadata hits, actual same-barrier
raw sharing, and exact expected answers. Small fixtures are unit tests only.

Actual LAION10M CPU tune q[0:512] passed mean recall@10 with original R64/PQ256:
B L768/w4/local16/R128 = 0.9732421875; C L768/w4/R128 = 0.9716796875. These are
functional quality results, not GPU throughput. GPU q0 C matched CPU top10
exactly; the initial no-cache GPU C q[0:32] also passed mean recall 0.96875.
Those initial runs predate the shared-cache implementation and are diagnostic.
The frozen B/C choices are in `frozen-tune-BC.json`; evaluation must not retune.

The later actual GPU A q[0:512] gate passed at probes1408/R128: recall **0.9734375**.
The failed probes512 configuration's loss matched its independently measured
region-coverage ceiling; it is not evidence against A. Frozen B/C CPU q[4608:8704]
quality is B **0.9775146484**, C width4 **0.97421875**. A separately frozen width16
control passed CPU training512 (**0.9720703125**) and held-out4096
(**0.9747558594**). GPU width16 q[0:32] matched CPU ordered IDs exactly. These
4096-query numbers remain CPU functional evidence, not 4096-query GPU timing.

Formal v5 warms the complete training ready32 window using the real cache and
gather path, then clears every validity bit and creates new L3/P3 models before
evaluation. Allocator workspace and compiled kernels stay warm. Source snapshots
v1–v5 and their change records are retained; formal execution must use v5.

Example (only when parent grants a GPU window):

```sh
CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=2 \
  python revisions/formal-v5/graph/run.py --org C \
  --offset 4608 --count 128 --ready 32 --beam 768 --width 4 --rerank 128 \
  --gt ../shared/gt-v3/exact_l2_ids.npy --out results/C-eval-rep0
```

The formal suite keeps identical timed instrumentation in every repetition;
complete model-event persistence is a separate post-main `--count 32
--full-events` diagnostic. Primary mean recall and completed-query answers are
not inferred from those diagnostics. Main per-kind cache-miss **object counts**
are recorded before query-union coalescing. Exact per-kind physical bytes are
available from the complete trace32, not fabricated for mixed main barriers.

No real HBF hardware is available. Model `performance_ready=false` remains in
force. A failed candidate or a slow Python implementation does not establish
that the architecture lacks research value, nor does it justify a controller.
