# Native B/C comparison contract — frozen before search results

2026-11-23. Objective: test whether actual closed-loop graph search leaves a significant bytes/dependency/throughput tradeoff after compatible strong existing methods, before proposing any HBF/FTL/controller mechanism. Top-8 coverage gaps from frozen HNSW traces are not evidence of irreducibility.

## Workload and quality

- Same real SIFT1M corpus, float32 dimension128, original IDs, squared L2, top10. Content hashes must equal the prior HDF5/causal-trace corpus. Test cohort is the same1,024 original query IDs. These are previously exposed research queries, not a newly unseen holdout.
- Tuning uses the first256 original query IDs excluded from that cohort. Cache/navigation query training uses the next512 disjoint IDs. Neither tuning nor cache training uses test queries. Detailed event capture uses a fixed first32 test queries, separately from performance runs.
- Exact top100 truth freshly computed against the full1M corpus with explicit distance/ID ties; source official ground truth retained for provenance, not blindly reused for another subset.
- Targets: recall@10 >=0.95 and >=0.99. Tune search L/beam/cache on tuning queries; retain the actual recall of every reported test point. Select configurations before test results. If a selected point fails its target on test, report failure; do not silently retune on test. Report measured quality/resource Pareto points, not invented interpolated latency.
- Initial native index-build controls R64,L128,PQ32B. Stronger compatible native options remain eligible; graph/layout construction may differ by algorithm and must be recorded. Within-framework same-graph comparisons isolate execution/layout effects where format/semantics allow. A cross-framework result does not isolate scheduling alone.

## Native families

1. Current official AiSAQ: full/partial inline PQ, rearrangement and legal PQ/cache controls; same-graph resident-PQ mode competes at the same total memory limit. Do not force a DRAM-free setting when resident PQ fits.
2. Page search: official Starling, and the paper-linked OctopusANN composition (memory navigation, page shuffle, page search, dynamic width). Bare page search or an unshuffled layout is an ablation, not the strongest page baseline.
3. Current official PipeANN native pipe search, with same-framework beam/page controls; preserve OSDI artifact identity separately. Current quantization, navigation and pipeline options must be considered rather than silently using an older default as strongest.

A component paper is not an executable combination. Every tested branch needs commit, build flags, patches, executable hashes and actual CLI. Unavailable/unbuilt branches are gaps, not defeated competitors.

## Hardware and execution

- Build/prepare on cloudsys02 (Intel Xeon Gold6338; root directory is rotational HDD). No HDD throughput will be presented as SSD/HBF evidence.
- Native measured search on cloudsys01, the same Xeon model and SOLIDIGM SSDPFKNU010TZ NVMe mounted at /mnt/nvme-pg. Isolated user-owned directory only. Preserve existing files. Available SSD space was about13GB at preflight; keep at least5GB free by staging only active benchmark artifacts if needed.
- CPU-only native ANN. These tests do not become GPU-native or HBF measurements merely because they inform that design space.
- All measured runs serialized on the same fixed CPU sets, concurrency1 and8, same query order and run protocol. Index builds and other experiment work must not overlap benchmark windows on the measured host. External host/device activity is recorded; contaminated runs are retained and invalidated, not silently removed.
- Verify O_DIRECT and successful completion lengths on each actual native I/O path. No fake SSD latency, simulated sense timing, drop_caches, device reconfiguration or global limits. Kernel page cache must not provide uncharged data caching to one implementation.

## Memory accounting

Candidate budget points256MiB and512MiB inclusive process memory, subject to checking native fixed overhead before selecting a feasible common budget. Record memory feasibility, never silently lift the cap for one baseline. Include resident PQ, navigation graph, node/PQ caches, queue/visited/scratch, metadata, I/O staging, thread pools, loaded libraries and query/output arrays. Construction memory is separate from serving memory and explicitly reported.

Use process high-water RSS plus sampled RSS/PSS and algorithm allocation settings. These are measured feasibility checks unless an actual hard cap can be applied safely; do not claim cgroup enforcement from sampling alone. Virtual address limits are not interchangeable with resident memory limits. Unused budget is legal but each family must be allowed to spend it on its compatible strong controls. Cache sizes advertised by a CLI are not the total process footprint.

## Metrics and profiling

- **Bytes:** sum actual submitted request lengths, successful completion lengths, unique page addresses, and speculative/unconsumed requests separately. Native n_ios/n_4k are audited against source; AiSAQ PQ512B operations and Pipe variable-size reads cannot all be multiplied by4096.
- **Dependency:** expose synchronous graph/PQ wait stages and pipeline submit/observed-complete/expand events separately. Native n_hops differs across implementations and is not a shared metric. A discovery-parent chain is a limited causal metric, not automatically the full ranking/control critical path; trace causal reconstruction must state which dependencies are represented. Async algorithms need not have a global round boundary.
- **End-to-end search:** loaded-index CPU query through returned top10, including native routing, PQ/scoring, I/O, selection and worker dispatch. Report native outer-batch wall throughput and per-query service latency, with index load/preparation/file output separated. Closed-loop concurrency does not establish open-loop queue-inclusive SLOs.
- Detailed traces/counters may perturb timing. Keep faithful/pristine and instrumented executables, check answer/quality agreement, and measure instrumentation overhead. Use minimally instrumented validated timing arms and separate detailed profile runs.
- Record /proc process I/O, NVMe diskstats, available thermal telemetry, CPU affinity, environment and before/after space. Host/device counters are supporting evidence, not record-level request attribution.

## Decision boundary

Initial practical significance threshold: >=10% end-to-end throughput difference under the same quality/budget/concurrency, supported by repeated paired runs rather than a single best sample. Report latency and bytes alongside it; fewer bytes alone does not pass. A winning existing composition closes the corresponding proposed new-mechanism motivation. If comparisons are within noise or no material room remains, stop that scoped proposal explicitly.

A baseline comparison can explain tradeoffs without proving a new design. A missing build, impossible memory setting, unavailable device, absent causal instrumentation or uncalibrated HBF model is a limitation—not evidence that a residual is unavoidable or nonexistent. No controller/FTL design is authorized by the results until a complete matched counterexample actually survives.
