# Native page-search baseline branch

Scope: actual closed-loop CPU/SSD search, not frozen-demand scheduling. No HBF simulator or GPU kernel is used. cloudsys02 is the build host; its storage is rotational HDD, so timings there must not be reported as SSD results. The parent coordinates NVMe execution on cloudsys01.

## Pinned primary artifacts

- Official [Starling](https://github.com/zilliztech/starling): `17dc3e8a011533a62374445f53963e951b72883a`.
- [PVLDB design-space paper](https://arxiv.org/html/2602.21514v2) links [IObench4DiskANN](https://github.com/LeonLee666/IObench4DiskANN); meta-repo pinned `b3a002ce7bb14e961b65f0988deee25459edf937`.
- Its C5/OctopusANN implementation is [LeonLee666/starling, dyn-page](https://github.com/LeonLee666/starling/tree/dyn-page), pinned `5940a781c27e27cb6e1762d70c7c1a4364dc151f`.
- C5 combines resident memory navigation, graph page shuffle, full page search and dynamic width. This is a stronger control than an isolated page-search toggle. This branch does not claim that every compatible alternative has thereby been exhausted.

Remote working root: `/home/kec23008/bc-native-closedloop-20261123/pagesearch`.

## Build and data contract

Native common data: `/home/kec23008/bc-native-closedloop-20261123/data/`, generated/frozen by parent. SIFT1M float32, 128 dimensions, binary uint32 `(n,d)` header followed by values. Query and truth IDs are parent-defined disjoint tuning, cache-training and exact historical 1,024-query holdout sets. The meta-repository's bundled SIFT LFS data is not substituted for these frozen inputs.

Native index: R=64, Lbuild=128, PQ=32 bytes/vector, raw float32 disk records; 1% native sampled navigator and native graph partition. `-B 0.03` is verified from source to produce floor(0.03*2^30/1e6)=32 PQ chunks; the runtime memory budget is **not** this builder parameter. Cache, mapping, navigator, query/GT, scratch, allocator/library RSS and thread count must be accounted independently.

Octopus compile succeeded with g++ and existing system Boost/libaio/tcmalloc. MKL ILP64 runtime comes from `/home/kec23008/miniconda3/lib`; matching official mkl-include 2025.0 headers come from the AiSAQ agent's isolated `aisaq/deps/include`. No global package or sysctl changes. Official Starling's nested oneTBB uses an SSH URL upstream; the exact pinned revision `c8504c4ec866eb474d323e9df326778f30f9850d` was recovered over HTTPS in the experiment checkout after the SSH fetch stalled. This changes transport, not source revision.

## Statistics and correctness instrumentation

`patch_statistics.py` adds optional `BC_STATS_PREFIX` export after the original timed query loop. It preserves native output-ID/distance files. Each query exports original `n_4k`, `n_ios`, `n_hops`, total time, comparisons and cache hits. A separate metadata JSON records the entire native query-loop wall time, query count, thread count, L/beam/navigation/cache configuration and reported load/cache/peak RSS.

In this page-search algorithm, `n_hops` means **nonempty frontier I/O batches**. It issues a batch, computes remaining previous-page mates/cache hits, then waits for current batch completion. This is an actual native iteration/I/O-wave count, not a universal dependency-DAG depth. Comparisons with completion-driven PipeANN must preserve this distinction.

The page-search async code does not update existing `io_us`/`cpu_us` counters, so exported metadata marks those timers invalid for that path. Zeroes must not be interpreted as zero CPU/I/O work. Each page request is 4KiB; read coverage is `4096*n_4k`. This is host submitted/completed page traffic, not physical NAND sensing.

Upstream async `get_events` checked only the count of completions. The patch also rejects negative/short completions, and asserts the existing helper receives only its native 4KiB requests. Successful-search decisions are unchanged. A pristine executable is preserved in `pristine/octopus-search`; parent-coordinated validation must compare output IDs/distances with the instrumented executable on the same frozen input before treating timings as valid.

## Current boundary

This file initially records preparation, not experimental success. Successful compilation/index construction is not recall/QPS evidence. Native search, exact quality audit, memory-budget feasibility, parameter selection, nonoverlapping repeated NVMe measurements and pristine/instrumented output agreement remain required. Raw logs, source diffs, exact binaries and generated index hashes will be retained.

## Completed preparation and diagnostic execution

The native R64/L128/PQ32 index was built successfully, then partitioned for 16 native passes and physically relaid out. The active shuffled disk file is 819,204,096 B; the unchanged beam-layout copy is retained separately. Runtime files are frozen under remote `bundle/indexes/` with `index-runtime.sha256`. The PipeANN agent may reuse the unchanged old-format beam graph and PQ files for its separate dynamic-beam control; the shuffled graph is not substituted into a direct-ID beam reader.

Native navigation alternatives at 1%, 10% and 25% sampling were built on the same corpus to permit useful allocation of the 256/512 MiB process budgets. Their sampled IDs, raw vectors, graphs and source logs remain preserved. The adapter exposes these alternatives rather than treating the 1% default as strongest. It also permits common 512-query cache training or native data-sample cache training. The latter uses only the common base corpus and is a legitimate competing training method; neither may use held-out query feedback. Training/initialization work and memory must remain recorded.

Initial native correctness tests on the 32-query diagnostic split completed on cloudsys02. At L=100, max width 8, navigator 1%/L=10 and cache=0, both methods reported recall@10=99.375%. Starling used 86.53125 pages and 11.46875 nonempty I/O batches/query; Octopus used 81.09375 and 16.40625. These are actual closed-loop request counts, not a fixed-top8 replay. The read counts and batch counts exactly matched 2,769/2,595 captured offset records, and all timestamps were ordered. Each method's returned IDs and FP32 distances were byte-identical to its pristine executable. The final independent `NATIVE_CORRECTNESS.json` additionally recomputes all returned distances directly in FP64 against the original common base/query values.

The diagnostic runs' HDD wall times must not be interpreted as SSD throughput or a tuned Pareto frontier. Their 32 queries are a correctness profile, not the 1,024-query heldout comparison. Initial peak GNU-time RSS for Octopus was 115,592 KiB with four threads and no hot-node cache; larger navigation/cache choices require their own measured budgets.

An early export mislabeled upstream RSS helpers as bytes; source inspection established that both helpers return integer-floor MiB. The initial `octopus-patched_L100.json` is preserved with that diagnosed labeling defect. Subsequent exports use explicit `*_rss_mib_floor`, and the authoritative external `/usr/bin/time`/process-tree monitor reports KiB. No value of 98/105/111 is treated as a byte footprint.

## Common adapter and proposed staged tuning

`run_case.py` accepts parent-compatible `--root`, `--index`, `--output`, `--split tune|test|profile`, `--kind timing|instrumented`, `--threads`, `--cpus`, `--width`, `--L`, `--budget-mib`, and `--cold`. Branch-specific options are `--method starling|octopus`, `--nav-percent 1|10|25`, `--mem-L`, `--cache-nodes`, `--cache-train common|native`, and `--use-ratio`. Its default CPU set is the parent's 32–39; formal invocations should pass it explicitly. `--cold` only skips explicit warmup and does not claim device-cache reset.

The adapter calls the parent's `monitor_native.py`, which acquires the shared cooperative lock. It computes strict recall independently from emitted IDs and frozen truth, retains the native tie-aware recall separately, reports actual per-query wrapper latency, whole native-loop QPS, mean requested bytes and named nonempty I/O batches, and checks the measured process-memory budget. Timeline capture is limited to the 32-query profile; ordinary timing cases do not arm it.

The final source captures each frontier batch's offsets and submit-begin/end, previous-page/cache computation end, and blocking-wait end. These are host batch boundaries, not individual device service times. Timeline runs are diagnostic; their throughput must not supply formal performance claims. The per-query wrapper timer encloses the actual native search invocation and includes its setup/return overhead, but not queries waiting in an external arrival queue.

Suggested tuning progression, restricted to the designated tuning queries:

1. Compare no-navigation and 1/10/25% navigator configurations at L=40/100, max width 8/16, zero cache. Retain measured-budget-feasible branches.
2. Tune L in 20/40/60/100/160/240 around each 95%/99% recall target and navigator search L in 4/16/32. Width remains 8/16 because the published dynamic policy itself caps at 16.
3. Allocate remaining budget to native hot-node cache (0/32,768/65,536/131,072 nodes as feasible), test common versus native training, and test use_ratio 0.5/1 at matched target recall. Do not compare unequal recall at one fixed L as final evidence.
4. Freeze the budget-feasible configurations before heldout queries; run repeated, nonoverlapping NVMe timing trials under the parent's monitor and include one-thread and eight-thread service points as scheduled by parent.

Example after authorized deployment:

```sh
python3 pagesearch/run_case.py --root /home/kec23008/bc-native-closedloop-20261123 \
 --index /mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/pagesearch/indexes \
 --output /home/kec23008/bc-native-closedloop-20261123/results/pagesearch-profile \
 --split profile --kind instrumented --method octopus --threads 8 --cpus 32-39 \
 --L 100 --width 16 --budget-mib 256 --nav-percent 10 --mem-L 16 --cache-nodes 0
```

At this preparation checkpoint, uploading derived indexes/runtime to cloudsys01 awaits the parent's explicit user-authorization response after automatic review rejected that destination transfer. No index/runtime transfer to cloudsys01 has been attempted by this agent. Root may update this status after authorization and actual deployment; neither an available adapter nor a successful build establishes that the matched NVMe comparison has occurred.

## Authorized deployment and NVMe preflight completed

The later explicit user authorization superseded the preparation checkpoint above. The frozen 1,105,355,300-byte index bundle, binaries and native training data were transferred to isolated cloudsys01 paths under the common measurement lock. All 16 manifest file hashes matched. The AiSAQ agent supplied the common MKL2025 runtime, and both native page-search binaries resolved every dependency. At verification the NVMe filesystem retained 9,434,030,080 free bytes.

Actual native 32-query preflight cases used 512 common warmups, T8/CPU32–39/L100/W16/memL16/cache0/use_ratio1. Octopus nav10%, Starling nav10%, Octopus nav25% reached strict recall .996875/.99375/.996875 and GNU peak process RSS 222280/223920/336696 KiB respectively. Native requested bytes/query were 331008/351616/330240, and nonempty I/O batches/query 13.25/6.21875/12.84375. Timelines matched native counts and monotonic host event order. All 960 returned distances independently matched exact FP64 recomputation from common base/query vectors.

A separate openat-only syscall trace confirmed the actual query-reader O_DIRECT open after ordinary metadata loading. All native checked asynchronous completions succeeded at 4096 bytes. An initial audit assertion incorrectly expected only one open; it was corrected to distinguish metadata and O_DIRECT opens using the retained raw trace. No native search rerun was needed for that audit correction.

All preflight timings are instrumented diagnostics and are excluded from formal throughput comparisons. Resource feasibility is measured rather than cgroup-enforced. No strongest-compatible residual, HBF bottleneck, or controller/FTL benefit is inferred. Formal tuning and heldout runs remain controlled by the parent. The final deployed CLI and raw evidence inventory are in `READY_RUN.md`; source, index, binary and adapter hashes remain frozen.
