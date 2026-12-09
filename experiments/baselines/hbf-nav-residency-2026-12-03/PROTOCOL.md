# GPU navigation residency comparison — 2026-12-03

Status: preparation; no new performance winner established.

All numerical preparation, indexing, simulation and measurements run on cloudsys02/kexin-server only. Local work is source/report authoring and artifact reading. Existing projects and foreign processes are not modified.

## Frozen question

With full vectors and original graph backed by the capacity tier, what should a fixed GPU-memory budget retain? Compare compressed codes + ordinary page cache, an author-native small pivot navigation graph + remaining cache, and compact cached adjacency + remaining cache. Combine pivot and adjacency where compatible. Include complete compressed resident CAGRA as a deployment control; do not force external navigation when it fits.

Compressed navigation itself is prior art (DiskANN, Starling, BANG, GustANN, HM-ANN, LAANN). Only investigate whether a measured residual survives their compatible capabilities. For fixed single-chain paths and uniform miss costs, mean dependent-miss minimization is exactly frequency caching; no criticality novelty exists in that special case.

## Data and quality

Use the existing native GustANN LAION10M workload, N=10,004,480, D=512, original FP32 squared L2. This is distinct from the earlier Text2Image blockgraph run; do not mix their numbers. Use source checksums and independently computed L2 GT.

- Cache/pivot-policy training: query rows [0,4096).
- Configuration calibration: [4096,4608).
- Untouched final evaluation: [4608,8704), 4096 queries.
- This supersedes the tentative 512-training split before new tuning: it would fit all observed training adjacencies in large cache configurations and give a saturated training signal. No new test outcomes were used for this change.
- Primary common floor recall@10 >= .96; target calibration margin >= .965 when feasible. Report actual recall and confidence, not a claim of identical recall. Failed quality settings do not enter latency comparisons.

## Resources and strong controls

Primary device algorithm budget 4 GiB; 8 GiB is a residency boundary control. Charge PQ, navigation, mapping, caches, visited/frontier, queries, selection and staging. Report CUDA context separately and physical peak. Host data backing and <=1 GiB pinned buffers are explicit. CPU supply/computation <=8 workers. At most 128 ready queries; timing runs serialized on an unoccupied A6000, with process monitoring. Other GPU work may share host resources: full host latency requires a quiet supply window or explicit contention limitation.

All native arms permit deferred terminal refinement because earlier exact-output experiments establish raw distance does not drive the native PQ frontier. PQ + whole-record page caching cannot be weakened by forced per-expanded-node raw scoring. Tune shared terminal R and beam on calibration. Retain native GPU frontier and actual cache-hit/miss supply paths.

Minimum controls: no auxiliary navigation + frequency/BFS-onehop page cache; author-native pivot entrance + remaining page cache; ordinary frequency compact-adjacency cache; training batch-tail-weighted compact-adjacency cache; compatible pivot+cache; budget-feasible official compressed CAGRA including low precision. A pivot that only changes entry selection must be labeled as such, not continuous small-graph traversal. Not all named papers are full reproduced systems.

The candidate critical ranking uses training paths only, with consecutive 32-query contexts and the sum of nonempty external-request waves as its objective. Both adjacency sets exclude the identical frozen record-cache prefix, with equal cardinality and full measured allocation checks. The older maximum-uncached-hop proxy and unconditioned overlapping sets are diagnostics only, not valid performance comparison inputs. This is a generic cost-aware cache heuristic, not an oracle, proof of critical-path latency, or new mechanism. Frequency caching is the mandatory equal-byte control. Uniform single-query miss-count negative control must not claim gains over exact frequency optimum.

Training source provenance matters: the first 512 request traces omit the initially supplied entry, whereas expanded traces for the remaining queries include it. Normalize that difference explicitly before assigning wave positions. Expanded query IDs are local to the source driver slice and require its declared offset. Earlier rankings affected by either mismatch are retained as invalid evidence and cannot authorize calibration.

## Measurement contract

Record per-query IDs, distances, recall, expanded sequence, adjacency/raw requests, physical cache misses, external-dependent waves, and GPU/host handoffs separately. Cache hits do not automatically remove host-controlled rounds. Allocation audit covers distinct raw and adjacency caches: a packed-raw hit never implies adjacency is resident.

GPU data-ready CUDA timing excludes backing-data wait. Complete CPU-memory/PCIe-fed request wall includes query setup, supply, control, selection and result return, excluding one-time index load. Time and trace passes separately; verify identical outputs. Final timed passes have warmup and >=3 repetitions, with cold versus persistent cache states stated.

HBF is an explicitly conditional model, not measured hardware. Never rescale PCIe time into HBF latency. Replay actual changed-arm traces with dependency barriers, banks/queues/credits and 3 TB/s link; give sense/bank sensitivity. Fixed-trace models alone cannot establish a changed-navigation algorithm's endpoint. No uncalibrated HBF QPS or p99 claims. Existing simulator calibration gates remain closed.

## Completion gates

Do not call the comparison complete from builds or traces. Need new split GT, budget-safe GPU execution, held-out recall, measured endpoint, model/measurement labeling, strong baseline ledger and multi-agent audit. If counters are unavailable, retain the failure and do not infer instruction utilization. Stop and report an actual access/resource blocker rather than silently substituting a CPU-only simulation for GPU retrieval.
