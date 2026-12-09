# Native PipeANN baseline: source/build/accounting status

2026-11-23. Working remote root: `/home/kec23008/bc-native-closedloop-20261123/pipeann` on cloudsys02. No SSD performance result is asserted by this checkpoint.

## Sources and native alternatives

- Official OSDI 2025 artifact: [thustorage/PipeANN release 0.1.0](https://github.com/thustorage/PipeANN/releases/tag/0.1.0), pinned `d18dcd16fece1c9d1dea356d783ebba2ed649e54` under `source/`. Retained as historical reference, not treated as strongest current implementation.
- Current official [PipeANN](https://github.com/thustorage/PipeANN), pinned `9fc73d09a1d6536ed4b6a58654c29225293b092d`, under `current/`. This native source has PQ/RaBitQ navigation, optional memory graph, dynamic PipeANN width, and both synchronous beam and pipelined search on a shared graph. Default build completed with OpenBLAS and bundled liburing. Use this source's static read-only path for comparison.
- Published design-space composition [LeonLee666/PipeANN dyn-beam](https://github.com/LeonLee666/PipeANN/tree/dyn-beam), pinned `6b71eae96b20bd25c2112357875921cdb3065865`, under `dynbeam/`. Its exact change to fork main is 17 lines in synchronous beam search plus compile flags: widths `{4,4,8,8,16,16,24,24,32}` progress with the search frontier. It is not identical to current official adaptive PipeANN. The fork built with the official MKL headers already staged by the AiSAQ agent and existing Conda MKL libraries, plus its bundled liburing configuration. It expects the historical index format, so it must use the page-search agent's old-format unshuffled graph, not the current-format official PipeANN index.

## Common inputs and completed index

The shared data manifest is `../data/manifest.json`, `complete=true`. Index construction consumes only the public SIFT1M base vectors; it does not consume the historical private trace or query sequence. Base `.fbin`: 512,000,008 bytes, SHA256 `8c7b3d999ba3133f865af72df078f77c2d248fdb80571d7ea1f1bb8e1750658e`. Original public-format SIFT base SHA256 is `21f66e2975057b5728ba56de1c825bac4f4d89d596609ae985741c6242631816`.

Native current Vamana build completed with R64, L128, PQ32, 8GB build budget, eight threads on CPU set 16–23, OpenBLAS one thread. Prefix: `indices/sift1m_r64pq32`. Disk graph is approximately 782 MiB, compressed PQ 31 MiB, and tags 3.9 MiB. The optional 1% native navigation index was built with R32/L64 and the current recommended RaBitQ8 representation; its index is approximately 2.8 MiB. Actual sampled vectors/IDs, all index files, build logs, GNU-time resource logs and hashes are retained. Source-specific graph builders are not claimed bitwise identical across all systems; comparisons must match dataset, recall and resource budgets.

## Timing versus diagnostics

`timing/` is a separate worktree of current official source. Its graph traversal core is unchanged. A driver adaptation adds identical in-process warmup, result export, outer search-call timing, and an explicit scratch-pool setting. `instrumented/` adds request/completion-observation counters and opt-in discovery-parent events to the same core. Both use native recommended `READ_ONLY_TESTS` and `NO_MAPPING` for static, unreordered beam/pipe indexes. Do not use `NO_MAPPING` with reordered page search.

The source patches are reproduced by `instrument_current.py`, `add_warmup.py`, and `add_sqpoll_policy.py`; full remote Git diffs are retained. `PIPEANN_SCRATCH_THREADS >= query threads` provisions two native buffers per declared thread instead of silently forcing the upstream minimum of 32 buffers. The original behavior remains available when the variable is absent. The same driver/header/resource adaptation is used in the pristine-core timing and instrumented binaries; detailed events are never used to claim uninstrumented performance.

`BC_WARMUP_FILE` executes the same configuration and L on the common 512-query cache-training split before the timed query loop, within the same index process. Warmup is charged to footprint and recorded, but excluded from search QPS. Without it, “cold” means no workload warmup; it does not promise all hardware caches are empty.

Native `n_ios` has different meanings: the current pipe path adds `read_io_size/4096`, while beam adds one per request. Pipe `n_hops` remains zero in upstream source and must **never** be interpreted as zero dependency rounds. The diagnostic patch records requested bytes explicitly and distinguishes observed completion from physical-device completion timestamps. A discovery-parent depth captures the executed graph-information chain; it is not a whole-system critical-path bound, and it omits global ranking dependencies.

Optional `BC_SQPOLL_POLICY=affinity` adds `IORING_SETUP_SQ_AFF` only to rings that request SQPOLL, selecting polling CPUs round-robin from the calling thread's actual `sched_getaffinity` mask. `off` is a separate non-SQPOLL control. The default upstream behavior remains when the variable is absent. Setup return codes, selected CPUs and available `/proc/self/fdinfo` SQ-thread fields are logged. Both search workers and polling threads must fit the same allowed physical cores; process-only GNU time is not enough to count unrestricted kernel polling CPU.

## Completed correctness-only capture

On cloudsys02, whose root storage is a rotational ST4000NM0115, the instrumented native pipe completed all 32 shared profile queries at L100, width4, no navigation graph. Recall@10 against the exact shared truth was 0.996875. All logical issued bytes/counts matched observed completions. The first query retains complete discovery/issue/observe-complete/expand events. A separate pristine-core run with width8 and memory-navigation L10 completed the same 32 queries, also reporting recall 0.996875. These verify execution and outputs; **their HDD throughput is not SSD or HBF evidence** and they are not a tuned comparison.

The first instrumented capture's peak RSS was 137,924 KiB; the pristine navigation capture's was 141,668 KiB, both one query thread with two preallocated buffers. Eight-thread peak memory still requires a controlled probe. Resource budgets are measured with the parent's shared runner, not inferred from PQ payload bytes alone.

## SSD transfer and run interface

At this checkpoint automatic approval review rejected transferring the generated index to cloudsys01, because authorization was specific to prior cloudsys02 trace uploads. No index transfer occurred and no workaround was attempted. The parent requested explicit authorization; follow the parent's latest decision before transferring. The index's public-only input provenance is recorded above.

After authorization, the intended SSD prefix is `/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/pipeann/indices/sift1m_r64pq32`. The parent owns the common `measurement.lock`; copies, native probes and measurements must use it. `run_case.py` executes one L/configuration in a fresh process through `monitor_native.py` and validates IDs against the shared ground truth. It writes configuration, per-query JSONL, native metadata and an external resource/SSD log. It supports `--kind timing|instrumented`, `--mode 0|2`, `--threads`, `--width`, `--L`, `--mem-L`, `--budget-mib`, and SQPOLL controls. Root coordinates the actual tuning and confirmation order.

No result here establishes an HBF residual, beats strongest compatible methods, or excludes the B/C research question.

## Final prepared checkpoint

Native navigation codes for RaBitQ1/4/8 completed on the same raw graph, with processed files approximately 31/77/138 MiB. The 10% native RaBitQ8 memory graph also completed (~28 MiB). Eight linked representation/navigation variants share one graph, with no duplicate graph bytes. A two-query native search smoke for each new codec loaded successfully; direct FP64 recomputation of every returned raw-vector distance has zero error. Observed smoke recall was 0.95/1.0/1.0 respectively; two queries are **not** a tuning or quality-validation result. The 10% graph is built and hashed but its query path remains for the initial authorized SSD functional probe.

`CORRECTNESS.json` additionally closes all three 32-query captures with maximum direct-FP64 distance error zero. A paired four-query pristine-core/instrumented-core run at identical width8/L100/nav-L10, with the same eight-query warmup fixture, produced identical ordered top-10 for 4/4 queries. The warmup fixture is a bounded interface smoke, not the formal 512-query cache training run. Recorded discovery-parent/issue/observed-completion/expansion sequences pass causality and byte/count consistency checks.

SQPOLL affinity setup returned success; `/proc/self/fdinfo` reported `SqThreadCpu: 16`, matching the process's single-core allowed mask for this functional test. The separate non-SQPOLL two-query smoke returned success and kernel fdinfo reported `SqThread: -1`, `SqThreadCpu: -1`. Its returned distances also have zero FP64 error. No unrestricted kernel-polling performance claim is made.

Both immutable bundles and all small evidence are frozen. See [READY_RUN.md](READY_RUN.md) for bundle hashes, extraction/layout, probe CLI, staged tuning proposal and outstanding baseline gaps. The runtime adapter defaults to the coordinator's CPU set 32–39 and reports linearly interpolated P99. Raw graph/PQ/nav/codecs have not been transferred to cloudsys01 at this checkpoint; the parent still holds the cross-host transfer approval request.


## Authorized cloudsys01 deployment completed

See DEPLOYMENT_REPORT.md and cloudsys01-probes/. All three8-thread native probes passed raw-distance audit, O_DIRECT and SQ affinity controls, and256MiB RSS check. No formal tuning/test comparison yet. Earlier pending-approval statements describe the prior checkpoint, superseded by explicit user authorization and this deployment.

## Independent audit, CQE guard and nav25

Independent matrix/implementation audit: INDEPENDENT_MATRIX_AUDIT.md. Root then authorized a corrective version: both native I/O readers now require exact successful CQE length; blocking requests carry per-request user_data. Both guarded binaries compiled on02, three32-query configurations passed independent FP64 validation, and guarded pipe output matched between timing/instrumented32/32. Activated on01 under the shared lock with old binaries retained; adapter/libraries unchanged. Full source patches, binary hashes and activation report are saved locally.

Additional native nav25 (250050 sampled base vectors; frozen IDs/hash; original native seed not exposed) built R32L64alpha1.2/RaBitQ8,8threads. All74,163,648 runtime bytes deployed tohome with shared-graph variants pq/rabitq4/rabitq8-nav25. Its2-query02 execution smoke passed direct FP64 audit. Formal01 resource/quality checks are delegated to root scheduling. All branch-owned builds/transfers/runs have ended.
