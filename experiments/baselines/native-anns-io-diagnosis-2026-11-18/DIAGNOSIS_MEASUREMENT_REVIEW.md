# Independent diagnosis measurement review

Current status: **all original diagnosis/correctness/quality suites, four ABBA stages, the 240-second privileged reproduction, the 480-second nominal-20-QPS reproduction with full drain, the 36-case equal-payload reallocation screen, the four-case, 1,024-query reallocation confirmation, and the selected-depth open-arrival confirmation with full drain pass artifact audit.** No serving audit remains pending. The low-load reproduction captures a prolonged nvme1 slow-completion state with contemporaneous calibrated block trace and SMART; its device-private cause remains unknown. Numerical checks ran on remote CPU only; no GPU/storage workload or root-side implementation was modified by this reviewer. Earlier pending/normal-only statements below describe historical checkpoints and are superseded by the completed low-load section. No measured QPS is certified as a physical-device ceiling or stable service guarantee.

## Integrity and measurement contract

`audit_diagnosis.py` independently verifies the 3 correctness cases, 30 screen cases, 18 matched depth-32 cases and 8 profiling-perturbation cases. All suites were complete before certification. It checks every query against the original same-qid `screen8_v1` or `quality8_v1`: candidate-position hash, unique-page hash, final top-10 IDs and exact distances are unchanged. BIGANN ground truth is read directly to recompute recall. All three correctness backends have eight exact CPU-reference successes.

The audit checks source snapshot hashes, including `raw_uring.hpp` and the saved driver, and per-case cache/inflight resource accounting. The original screen manifests lacked `run_phase`; the auditor obtains that field from the declared plan instead. Native worker-buffer bytes are `inflight × 256 × 4096`, not `worker_budget × 256 × 4096`. The declared common worker budget is 32, but actual native threads are `inflight` for the two pread designs and two for io_uring.

Native detail sampling follows the declared first-16 then every-32nd request policy, capped at 96. Therefore each 64-query profiled case has 17 profiled queries; it is not a full 64-query extent trace. The auditor verifies sample selection, per-query extent/read-byte/requested-page counts, stage and detail timestamp ordering, completion observations, CPU counters and the stored diagnostic summaries. Caller CPU contains its build/submit/drain costs; credit-wait CPU is nested in submit and must not be added again. Worker copy and cache-put are separate in the corrected code. io_uring submit/reap CPU is apportioned across completed/submitted batches and excludes other kernel threads/interrupt work.

Concurrency is checked by **buffer slot**, not by worker identity: one io_uring owner legitimately has concurrent operations. No sampled buffer is reused before its previous copy completes. Observed global sampled read concurrency reaches the configured 16 or 32 in every profiled case and never exceeds it. Shared-pool pread can direct all slots to one disk, while per-disk pread and io_uring respect half-depth per disk. Detailed events are a subset, so their concurrency is an observed lower bound on full-run concurrency; source-level ownership establishes the cap. A reported peak of zero in profiling-off certificates means no detailed sample was collected, not that no reads occurred.

Process CPU is measured over the cohort and full drain, before result serialization. Native thread snapshots have Linux tick resolution. Profiled CPU sums are bounded by whole-process CPU, but profiled per-query CPU means must not be treated as whole-cohort means. The preserved `correctness_v1`/`pre_cv_reference` artifacts precede the corrected CV/accounting code and are not pooled into the final comparisons. No failure or slow result has been discarded by this review.

## Completed matched comparisons

Backends: **b0** shared pread pool; **b1** per-disk pread pools; **b2** per-disk io_uring owners. The table holds active queries at four, coalescing gap eight, maximum extent 64 pages, and cache capacity zero. Each entry shows the two measured 64-query runs.

| Native inflight cap | Backend | QPS, first / reverse-order repeat | Process CPU ms/query, first / repeat |
|---:|---|---|---|
| 16 | shared pread | 24.480 / 24.447 | 68.521 / 69.089 |
| 16 | per-disk pread | 28.453 / 28.438 | 59.501 / 60.903 |
| 16 | per-disk io_uring | 29.702 / 27.969 | 33.290 / 34.683 |
| 32 | shared pread | 23.961 / 26.136 | 74.453 / 60.363 |
| 32 | per-disk pread | 29.843 / 29.818 | 56.430 / 57.327 |
| 32 | per-disk io_uring | 29.782 / 29.724 | 32.242 / 31.435 |

The measured comparisons support two limited claims: separating disk service provides throughput headroom over the shared pool on these runs; io_uring substantially reduces process CPU versus per-disk pread while giving similar depth-32 throughput. They do not establish that io_uring universally improves throughput over a matched per-disk pread implementation. Results at a larger depth must not be presented as an equal-depth backend win.

The broader screen includes 0/256/1024 MiB caches, io_uring depth 16/32, gaps 2/8/32, and active-query counts four/eight. The audit preserves every case; it does not select a best short run as steady capacity. Existing compatible software methods still expose measurable optimization space, so the older storage-path limitation was not evidence of a fully optimized physical-device ceiling or a controller-specific irreducible residual.

## Profiling perturbation

All eight perturbation runs have identical same-qid demand hashes and outputs, fixed depth 32 and cache zero. For each backend the order is off/on/on/off.

| Backend | Off QPS, first / last | On QPS, first / second | Off p99 ms, first / last | On p99 ms, first / second |
|---|---|---|---|---|
| shared pread | 24.953 / 25.914 | 26.609 / 26.280 | 449.39 / 445.98 | 646.73 / 485.32 |
| io_uring | 30.083 / 30.568 | 30.746 / 30.579 | 431.90 / 643.28 | 659.21 / 624.82 |

The short runs do not show a throughput collapse from bounded profiling, but do not tightly bound perturbation, particularly p99. Trace-on being faster is not negative measurement overhead. Profiling-off disables per-request detailed profiling; the io_uring implementation still timestamps and accounts submission/reap batches internally. This is an on/off comparison of retained detailed diagnostics, not a proof of zero instrumentation in the off implementation. Use completed unprofiled longer runs for headline serving performance.

## Device telemetry and retained observer effects — initial short-screen checkpoint

`audit_devices.py` verifies complete telemetry streams and saves raw per-interval disk/CPU/process deltas. Across screen_v1 (85 samples), screen32_v1 (56), and perturb_v1 (27):

- nvme1 Composite and Sensor 1 readings range from 39.85 to 44.85°C; alarm is always zero. Sensor 2 remains between 31.85 and 43.85°C across these suites.
- PCIe link, runtime status, controller state and AER contents do not change. The collected AER totals remain zero; runtime state stays active.
- No measured diskstats interval has nvme1 average read await ≥5 ms. This declared screening threshold is not a proof excluding every subsecond stall; the original prolonged slow state has not been reproduced in these short tests.
- Permission-denied process-I/O reads remain numerous (277–284 depending on suite). Whole-device telemetry cannot establish exclusive process attribution.
- A nvme1 `temp3_input` read takes **995.8 ms** during screen_v1; the overall sample lasts 1,030.1 ms. screen32 records a 503.0 ms temperature read. These events and their exact timestamps remain in the certificates. The read-only temperature monitor can issue device admin reads and is not assumed nonintrusive.

The original 35/20-QPS severe slow windows remain valid evidence and are not invalidated by these normal short runs. Current normal temperatures and an absence of AER changes do not retrospectively diagnose those windows. At this initial checkpoint, privileged SMART, power-feature, and block-trace evidence was pending. Subsequent privileged evidence appears below.

## Artifacts and the initial screen-stage audit gate

The local and remote directory both contain `audit_diagnosis.py`, `audit_devices.py`, the four suite `*_independent_audit.json` certificates, and three `*_devices_independent_audit.json` certificates. The latter retain all device intervals, individual temperature read times and permission failures. Raw service/manifest/NPZ/suite artifacts remain in the remote run directory.

At the screen-only checkpoint, the next gate was a longer open-load comparison: regenerate all arrivals, account for every returned/failed request and drain, match outputs to quality references, compare resource/depth/arrival semantics, retain slow windows, align telemetry, and distinguish storage completion behavior from physical-media cause. The completed ABBA section below now documents that gate; it does not establish a media-private cause or stable capacity.

## Addendum: registered paths and six completed 1,024-query cohorts

The independent auditor now also passes `registered_correctness_v1` (two eight-query cases, all exact-reference equal), `registered_screen_v1` (18 cases), and six complete 1,024-query cohorts. Every query again matches the original quality8 candidate/page hashes and final IDs/distances. Each cohort has recall@10 **0.960546875** and 47 profiled requests under the same bounded selection rule.

New **b3** registers fixed files; **b4** additionally registers the existing read buffers and uses `IORING_OP_READ_FIXED`. Source review and the ledger agree that b4 pins 32 existing 1-MiB buffers, not an extra 32-MiB payload copy. Each of two rings registers one file and its own 16 buffers; teardown unregisters/destroys rings after draining and before freeing payload. The 32-depth ring mappings total 3,328 logical bytes / 16,384 page-rounded bytes. Kernel registration metadata remains explicitly unknown (`null`), so exact equality of total kernel memory cost is not demonstrated. Registration/setup time is recorded outside the warm serving cohort.

| Cohort | Backend / depth / cache MiB | QPS | p99 ms | Actual read bytes |
|---|---|---:|---:|---:|
| quality_shared_v1 | b0 / 16 / 0 | 24.303 | 523.78 | 81,947,492,352 |
| quality_partition_v1 | b1 / 32 / 0 | 27.017 | 573.39 | 81,947,492,352 |
| quality_uring_v1 | b2 / 32 / 0 | **13.668** | **4,726.04** | 81,947,492,352 |
| quality_registered_v1 | b4 / 32 / 0 | 27.572 | 902.95 | 81,947,492,352 |
| quality_cache_v1 | b3 / 32 / 1024 | 27.786 | 997.26 | 81,341,743,104 |
| demand_diagnostic_v1 | b4 / 32 / 0 | 27.735 | 884.69 | 81,947,492,352 |

These are not all equal-depth comparisons: the shared cohort uses depth 16. The cache cohort has 98,240 cache hits among 10,553,689 page requests, and reads about 0.739% fewer bytes. Actual bytes are recorded and not assumed equal merely because page-demand hashes agree. Fine details and resource checks, including observed 32-slot caps for registered paths, pass.

**The 13.668-QPS unregistered run is a valid retained slowdown, not a registration speedup denominator.** Its serving window starts at 22:55:51.371836 UTC and lasts 74.917 seconds. `audit_case_timeline.py` independently aligns its bounded extent events, per-query I/O and device/CPU counters; `quality_uring_v1_timeline_independent_audit.json` preserves the full bins.

| Seconds from cohort start | Completed queries | nvme1 read MiB/s | nvme1 interval-mean r_await ms | Sampled nvme1 completion-proxy mean ms |
|---|---:|---:|---:|---:|
| 0–10 | 10 | 37.28 | 36.63 | 36.02 |
| 10–20 | 8 | 35.40 | 34.32 | 33.17 |
| 20–30 | 11 | 35.05 | 30.01 | 30.29 |
| 30–40 | 28 | 89.75 | 28.33 | 25.64 |
| 40–50 | 272 | 986.74 | 0.71 | 0.65 |
| 50–60 | 286 | 1,017.45 | 0.72 | 0.65 |
| 60–70 | 283 | 1,072.98 | 0.70 | 0.62 |

During the first 30 seconds, nvme0 average read await remains roughly 0.63–1.05 ms; sampled native disk0 completion spans are near 1–2 ms. Whole-system CPU busy averages only 0.64–1.80% in those bins. The largest individual query I/O envelope is 12.795 seconds. This identifies the same **nvme1 slow-completion state** at both the native API and diskstats layers, not a primary CPU bottleneck. Native 16 logical extents per disk can produce a larger block-layer queue: block requests can split an extent, and the two queue counts are not identical units.

The run's recorded Composite/Sensor 1 temperature is 41.85–45.85°C, alarm stays zero, and link/runtime/AER counters do not change. The temperature monitor itself has one 738.7-ms sensor read. The recorded evidence does not identify the controller-private cause and does not provide proof against all thermal or firmware mechanisms. Original and current slow windows must remain in reported results.

The other quality serving windows do not show the same long slow state. `registered_screen_v1` and `demand_diagnostic_v1` each have one telemetry interval above the coarse 5-ms read-await threshold, but **outside serving windows**, with only three and one completed reads respectively; these must not be misreported as serving slowdowns. The 18-case registered screen itself shows around 28.55–30.85 QPS across b2/b3/b4, not the twofold gain suggested by comparing the anomalous quality denominator to a normal registered run. The subsequently completed ABBA experiment is reported next.

## Completed ABBA long-window audit

All four stages now pass `audit_diagnosis.py`, `audit_open_diagnosis.py`, `audit_devices.py` and `audit_case_timeline.py`. Each uses 120 seconds of nominal 35-QPS Poisson arrivals, followed by unrestricted drain. A is shared pread, depth 16, no cache; B is per-disk fixed-file/fixed-buffer io_uring, depth 32, 1-GiB LRU. This compares compatible **whole combinations**, not isolated backend changes at equal depth/cache.

The two members of each seed pair have exactly identical normalized arrival times and qid sequence. All four source-hash sets are identical; all returned candidates/pages/IDs/distances match the reference. Every generated request returned successfully, including late completions. The independent certificate is `ABBA_INDEPENDENT_AUDIT.json`.

| Stage | Seed | Arrivals | Completions in 120 s | Window QPS | QPS through drain | p99 latency s | Extra drain s | Process CPU ms/query |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A1 shared | 20261121 | 4,243 | 2,926 | 24.383333 | 24.526443 | 52.938820 | 52.997289 | 62.213811 |
| B1 optimized | 20261121 | 4,243 | 3,350 | 27.916667 | **15.780382** | **147.742910** | **148.878264** | 44.251474 |
| B2 optimized | 20261122 | 4,280 | 3,353 | 27.941667 | 27.980307 | 32.582875 | 32.964816 | 35.613304 |
| A2 shared | 20261122 | 4,280 | 2,963 | 24.691667 | 24.721453 | 52.593291 | 53.129293 | 66.516904 |

Outstanding requests at the 120-second boundary are respectively 1,317 / 893 / 927 / 1,317. Actual read bytes are 339,658,190,848 / 337,156,018,176 / 339,640,659,968 / 342,321,393,664. B1/B2 have 445,475 / 435,325 page-cache hits. These byte reductions and different depths are charged explicitly, rather than attributing all differences to registration.

**B1 develops another severe nvme1 slowdown after the arrival window closes.** The high-await device intervals span approximately 132.985–245.985 seconds from B1 start. From 140 through 230 seconds, ten-second bins complete only 9–14 queries, with nvme1 around 38–44 MiB/s and interval-mean read await around 27–33 ms. Thus its superficially better window QPS hides substantially worse complete-cohort throughput and p99. Registered buffers and cache did not eliminate this observed slow state.

The bounded detailed profile in B1 ends at rid 2,560 and 91.919 seconds, so it **does not cover this slow interval**. B1's supporting evidence is its full per-query I/O envelopes plus continuous device counters; the detailed slow-extent evidence in the earlier quality_uring cohort is a separate experiment and must not be spliced into B1. All profiles remain capped at 96 queries. B2 and A2 each have one sparse high-await sample before their serving epoch, not a comparable in-serving prolonged slowdown.

All four unprivileged device streams retain zero temperature alarms, unchanged PCIe/controller/runtime/AER state, and no new read errors. B1's Composite/Sensor 1 maximum is 46.85°C and Sensor 2 maximum 53.85°C. A2 reaches 47.85°C / 57.85°C without the same prolonged slow state. These observations do not identify the device-private mechanism. Monitor sysfs reads themselves remain nontrivial: A2 records a 1,283.6-ms Sensor 2 read.

There is one additional comparability limitation: user-started privileged SMART/process monitoring begins **50.484 seconds into A2**. The initial BPF probe fails compilation, so it contributes no block-trace evidence, but SMART/admin and process reads are extra instrumentation that A1/B1/B2 did not have. The table is valid measured behavior; the second pair is not a perfectly controlled identical-instrumentation causal comparison. No stage sustains its nominal 35-QPS input, and these results do not certify a stable 28-QPS service capacity.

## Privileged evidence coverage — initial collection and clock audit

The initial privileged collection `privileged_20261118T231355Z` was independently snapshotted at 23:16:36 UTC with 17 valid SMART samples. Its first sample is 23:13:55.270485 UTC: **after A1, B1 and B2 have all drained**. It overlaps 122.645 seconds of A2. It cannot retrospectively explain or exclude thermal/error mechanisms in the earlier slow windows.

Within that snapshot, nvme1 reports critical_warning=0, media_errors=0, error_log_entries=0, zero warning/critical-temperature minutes and zero thermal T1/T2 transition/time increments. nvme0's error-log count remains at two, with no increment. Raw 512-byte SMART fields were independently decoded and checked against the collector's interpretation. Current power-management/APST feature reads are settings, not historical instantaneous autonomous power states.

Root process-I/O counters have an attribution trap: PID 1/systemd jumps by about 1.36 TB while the benchmark process's observed read increment is about 238.7 GB. Parent counters can inherit waited-child accounting; they must not be interpreted as an independent physical read stream or summed across process ancestry. The benchmark PID is independently linked to its saved thread ledger. Ten-second snapshots also miss short-lived processes; external-I/O absence is not established for intervals outside coverage.

The replacement privileged collection `privileged_20261118T231642Z` attaches BPF successfully and covers a separate 240-second optimized reproduction, now completed and audited below. **It is a separately instrumented reproduction, not a performance-comparable replacement for ABBA.**

The BPF output's `MONOTONIC_NS` label is misleading on this installed bpftrace 0.20.2: timestamps track `CLOCK_BOOTTIME`. The 20 bracketing calibration reads constrain BOOTTIME−MONOTONIC to **[79,319,422,265,863, 79,319,422,265,966] ns**, a 103-ns interval. `audit_bpf_snapshot.py` applies this offset and checks readiness against the collector's Python monotonic anchor. Calibration must be rechecked if suspend occurs. Device mapping is nvme0n1=259:0, nvme1n1=259:2.

The available successful trace reports nearly all issued requests as `no_insert`; no usable insert-to-issue population has appeared in the first audited snapshot. Therefore missing insertion events do **not** mean zero kernel queue delay. Issue-to-final-completion intervals are useful lower-stack evidence but still include driver/controller/media behavior. Map prints are asynchronous cumulative snapshots; their differences are approximate intervals, not atomic five-second partitions. The parser excludes the currently unclosed output block and preserves requeue/partial/error/overlap counters and clock uncertainty.

## Completed 240-second privileged reproduction

`privileged_repro_v1` uses b4/depth32/1-GiB cache, seed 20261123, 240 seconds at nominal 35 QPS, plus full drain. All **8,516** arrivals return successfully with unchanged per-qid demand/output identity. There are 6,725 completions within the arrival window and 1,791 requests outstanding at its end. Window QPS is **28.020833**, complete-cohort QPS **28.060262**, p99 **63.335311 seconds**, and extra drain **63.489726 seconds**. The complete request/schedule/backlog audits pass; the high p99 is mostly accumulated admission delay under an arrival rate above completion rate.

This reproduction does **not** reproduce the earlier prolonged nvme1 slow state. Its sole diskstats interval above the coarse 5-ms threshold occurs before serving starts, with five reads. Native mean I/O is 136.761 ms and p99 I/O is 874.867 ms. The lack of reproduction does not invalidate the earlier slow windows.

The independently calibrated block-trace comparison uses 300.000 seconds of fully contained intervals, omitting 3.352 seconds at the beginning and 0.138 seconds at the end. It records:

| Device | Completed reads in included BPF intervals | Mean driver issue→completion ms | Cumulative maximum by interval end ms |
|---|---:|---:|---:|
| nvme0n1 | 5,859,926 | 1.033515 | 37.024576 |
| nvme1n1 | 5,344,938 | 0.701414 | 28.796279 |

These are driver-layer request observations, not native extents or NAND sense operations. The maximum is cumulative and may include earlier startup requests. Only **27** nvme1 insert events have queue-time observations against millions of issue/completion events; their mean cannot characterize the unsampled insertion path. nvme0 reports **one overlapping pointer observation**, so the trace is not described as perfectly lossless; counters and this anomaly are preserved. No requeue/error counter appears in the included intervals. Independent clock rechecking at 23:22:47 UTC overlaps the initial 103-ns offset bracket.

Thirty SMART samples fall within the cohort. Both devices report zero increments in media errors, error-log count, temperature-warning minutes, and thermal T1/T2 transition/time counters. nvme1's Composite range is 313–321 K. This is evidence about a normally completing reproduction, not a retrospective exclusion of thermal activity in B1 or quality_uring_v1. Root SMART reads themselves reach 635 ms in the available surrounding snapshot; monitoring remains explicitly charged as an experimental difference.

In full in-cohort root-sampling intervals, the benchmark process accounts for 651,010,994,176 read bytes and matches its own saved thread ledger. The largest surviving non-benchmark read-counter deltas are tens of MiB, far below benchmark traffic in those intervals. This limited observation does not exclude short-lived processes or apply outside sampled coverage, and parent/waited-child counter totals are not summed.

All evidence is preserved in `privileged_repro_v1_*_independent_audit.json`, including the root association certificate, plus timestamped raw BPF/SMART snapshot directories. The separately instrumented 480-second low-arrival-rate run was unfinished at this checkpoint; its completed audit follows.


## Completed 480-second low-load reproduction and same-run slow state

`privileged_lowload_v1` uses b4/depth32/1-GiB cache, active four, gap eight, seed 20261124, nominal 20-QPS Poisson arrivals for 480 seconds, `--no-profile`, followed by full drain. **All 9,590 generated arrivals return and match their exact reference demand hashes, IDs and distances.** Independent reconstruction verifies the schedule, every backlog sample, latency statistics and completion count. Bounded native detail is intentionally absent; no sampled native extent claim is made for this run.

There are 8,548 completions inside 480 seconds and 1,042 requests outstanding at arrival end. Window QPS is **17.808333**, complete-cohort QPS **11.514041**, and extra drain **352.896186 seconds**. p50 latency is 100.222 ms, p95 355.768 seconds, and p99 **361.199330 seconds**. Mean admission delay is 33.356 seconds; p99 admission delay is 361.014 seconds. These include late requests rather than silently dropping them. An input rate below previously observed normal throughput does not establish stable capacity in the presence of this slow state.

The first high-await disk interval begins at 23:30:17.327070 UTC, +422.729 seconds into this run, before arrivals stop. Calibrated BPF intervals independently show the onset near 23:30:17.502641. The following two **post-hoc diagnostic windows are within this same artifact**, not a cross-run before/after performance experiment. Device and BPF columns use fully contained sampled intervals; their exact coverage is retained in `privileged_lowload_v1_same_run_states_independent_audit.json`.

| Same-run interval | Normal +360–410 s | Slow +430–790 s |
|---|---:|---:|
| Query completions / window seconds | 1,032 / 50 | 392 / 360 |
| nvme1 issue→completion mean ms | 0.694451 | **29.001349** |
| nvme1 read MiB/s | 746.514 | **39.854** |
| nvme1 read-weighted diskstats await ms | 0.701364 | 28.996423 |
| nvme1 average queue size | 9.178854 | 20.354604 |
| nvme0 issue→completion mean ms | 1.027947 | 1.135258 |
| nvme0 read MiB/s | 812.642 | 43.407 |
| Whole-system CPU busy % | 4.823843 | 2.067188 |
| nvme1 write KiB/s | 161.447 | 164.569 |
| Either device discard bytes | 0 | 0 |
| nvme1 SMART Composite K | 313–320 | 319–321 |
| nvme1 SMART Sensor 2 K | 321–327 | 320–327 |
| SMART thermal/media/error counter increments | 0 | 0 |

BPF coverage is 45.000 / 355.000 seconds, and device coverage 48.734 / 359.240 seconds, inside the two windows. No requeue/error/overlap event is reported in their included BPF differences. Nearly all requests still lack insertion observations, so **insert-to-issue queue delay remains unmeasured**. Asynchronous cumulative map prints are not atomic intervals.

The slow window has contemporaneous below-submission evidence: nvme1 requests take about 29 ms between block issue and final completion, while nvme0 remains around 1.14 ms and CPU busy is low. This supports a **lower storage-stack slow-completion state plus propagated admission/I/O waiting**, rather than merely a GPU producer or user-space submission starvation explanation. It does not isolate NAND, firmware garbage collection, autonomous power states, interrupt scheduling, vendor-private thermal behavior or any other device-private cause. Lower nvme0 throughput during the same window can reflect the end-to-end dependency bottleneck; its service latency did not show nvme1's large increase.

The benchmark process accounts for 30,881,648,640 read bytes in interior slow-window root intervals. The largest other observed read increments are only a few MiB (including PID 1's inherited-accounting caveat). nvme1 writes remain about 165 KiB/s and no discard traffic appears. This does not show a competing traffic flood. It does not prove exclusive attribution: short-lived processes, edge gaps and waited-child inheritance remain limitations. Monitor writes and admin reads are real perturbations and are retained, not subtracted.

The final root snapshot has 120 SMART samples through 23:36:40.457240 UTC; all thermal transition/time, warning/critical-temperature, media-error and error-log deltas are zero. Critical warnings remain zero. The final BPF audit has 238 closed snapshots and no negative cumulative-counter deltas. A run-end clock calibration brackets BOOTTIME−MONOTONIC at [79,319,422,265,856, 79,319,422,265,975] ns, overlapping the initial bracket. The root collector stopped before the final workload drain: the full-cohort BPF certificate includes 795 seconds of internal intervals, omitting the first 2.904683 seconds and **last 34.991505 seconds**; SMART coverage ends about 27.037 seconds before drain. Therefore recovery after root coverage is censored, and final-drain causes cannot be inferred from this root trace.

The original raw snapshot directories, calibration files, completed workload certificates, full per-interval deltas and CPU-only replay scripts are preserved. `audit_bpf_workload.py --prefix privileged_lowload_v1 --allow-censored-root` explicitly records this coverage limitation rather than treating absent final trace as zero activity.

The low-load workload visibly recovers around +805–810 seconds, close to the privileged collector stopping. The final BPF intervals do not cover this recovery. **Recovery cannot be established as independent of monitoring, and the evidence does not exclude monitoring changing slow-state duration.** Earlier B1 and quality_uring slow windows occurred without this successful BPF probe, establishing that BPF is not necessary for those observed slow states; that does not prove this later 360-second slow window was unperturbed.

## Equal-payload resource reallocation screen

All 36 completed `reallocate_screen_v1` cases pass source/hash, per-qid identity, recall, CPU/detail and resource audit. The design crosses depth 32/64/128, active queries four/eight, coalescing gaps two/eight/32, then repeats in reverse order. Gap 32 also uses a 256-page maximum extent instead of 64; it is a combined coalescing configuration, not an isolated gap effect.

For depths 32/64/128, cache capacities are respectively 1,024/992/928 MiB and aligned native buffers 32/64/128 MiB: **1,056 MiB aggregate payload is fixed**. Actual native owner threads remain two; constructor `workers=depth` is not the CPU-thread count. The Python I/O pool, eight preallocated host query slots and GPU-state ledger are unchanged. Registration/pinning and io_uring mappings are explicitly recorded; ring metadata changes with depth and unknown kernel metadata is not claimed equal. This is an equal cache-plus-read-buffer payload comparison, not exact equality of all host/kernel memory.

At active four / gap eight, the two runs give depth32 **30.769 / 30.865 QPS**, depth64 **30.673 / 30.886**, and depth128 **31.455 / 31.468**. The roughly 2% short-run difference motivated the completed 1,024-query confirmation below; it is not evidence of stable capacity. All alternatives, including the first depth32/active4/gap2 result **22.061 QPS** and its **26.956-QPS** repeat, are retained. That difference has not been assigned a cause. Each 64-query case has 17 detail samples; sampled concurrent slots reach but never exceed the declared global and half-per-disk caps, including 128 total / 64 per disk.

This screen has no successful privileged root collector running. The unprivileged monitor reports no read errors or link/runtime/AER changes, and nine coarse high-await intervals across the entire wrapper. Independent alignment places all nine in or partly overlapping depth128 / gap32 / max-extent256 cases. nvme1 throughput in these intervals is 1,094–2,058 MiB/s while both devices have larger queues; these are not evidence of the earlier prolonged ~40-MiB/s nvme1 slow state. The 22.061-QPS first gap2 case is not among those flags; its cause remains unassigned. Monitor Sensor 2 reads reach 892 ms and process-I/O permissions are incomplete. A depth128 ceiling remains a configured search boundary, not a measured hardware peak.




## Completed reallocation confirmation

All four 1,024-query cases pass the independent identity, full result, source snapshot, registered-resource and sampled-concurrency audits. Each has recall 0.960546875 and 47 detailed samples. The order is depth32, depth128, depth128, depth32, with cache sizes adjusted to preserve the 1,056-MiB cache-plus-native-buffer payload. The monitor has zero high-await threshold flags and no state/error changes; its longest sensor read is 674.9 ms. There is no root block trace in this cohort.

| Depth / cache MiB | First QPS | Repeat QPS | First p99 ms | Repeat p99 ms |
|---|---:|---:|---:|---:|
| 32 / 1024 | 27.745905 | 27.999579 | 839.106102 | 817.915597 |
| 128 / 928 | 28.524804 | 28.472774 | 664.895571 | 589.459851 |

This confirms modest local throughput headroom under the declared payload budget. It does not establish a physical ceiling, an isolated register-buffer benefit, a stable capacity, or elimination of the slow state. The selected depth128 open-arrival/full-drain run was the remaining gate at that checkpoint; its completed audit follows.


## Final selected baseline open-arrival audit

`reallocate_load_v1` completes all **4,243** Poisson arrivals at nominal 35 QPS over 120 seconds, followed by full drain. It uses b4 / depth128 / cache928 MiB / active4 / gap8 / extent64. The exact normalized arrival times and qid sequence match original A1 and B1, and the native service/CPP/header hashes match. Both the new load driver and its saved reallocation helper hashes verify. Every output and demand hash matches the original same-qid reference. All 96 bounded detailed samples pass timing/CPU/ownership checks and reach the 128 total / 64-per-disk read cap without exceeding it.

| Measured property | Selected depth128 open run |
|---|---:|
| Arrivals / all completions | 4,243 / 4,243 |
| Completions in 120 s / pending at end | 3,396 / 847 |
| Window QPS | 28.300000 |
| QPS through complete drain | 28.467879 |
| Extra drain seconds | 29.045223 |
| p99 end-to-end latency seconds | 29.145871 |
| Mean / p99 admission delay seconds | 14.785240 / 29.007079 |
| Mean / p99 I/O milliseconds | 134.705042 / 657.545869 |
| Actual read bytes | 337,321,209,856 |
| Cache hits / page requests | 412,635 / 43,740,055 |
| Process user+system CPU seconds | 144.849714 |

The selected run's host payload, GPU allocation and registered-resource ledger match its depth128 closed confirmation. Its cache-plus-native-buffer cap is 1,056 MiB. Ring/kernel metadata exclusions remain explicit. It has one coarse high-await device interval **9.659–8.659 seconds before the serving epoch**, containing one nvme1 read; it is not an in-serving slowdown. No prolonged serving slow state, read error or PCIe/runtime/AER change appears in the unprivileged trace. The longest sensor read is 486.2 ms. No privileged BPF collector runs during this experiment.

This completed cohort is a measured best-tested configuration, not an exhaustive optimum or a service-capacity guarantee. The whole-cohort difference from B1's 15.780-QPS slow-state result cannot be attributed to depth128: the paired schedule is exact, but device state is not controlled. The ~2% closed confirmation is the more appropriate local evidence for this reallocation. This final run still accumulates 847 pending arrivals under nominal 35-QPS input.

## Final evidence decision

**Pass for artifact correctness and bounded measurement claims; no approval for a physical-device ceiling or HBF-specific mechanism claim.** Real GPU candidate production, real direct reads, GPU exact consumption, offered arrivals, admission delay and full drain are linked within each workload. Compatible existing methods improve the ordinary path, and modest additional depth/caching-budget reallocation is measured. The large slow-state degradation is independently localized below user submission through same-artifact block issue→completion observations. The private cause, missing insertion delay, instrument-free slow-state duration and recovery remain unresolved.

These SSD traces do not establish HBF sense supply, bank-buffer reuse, bank imbalance or controller redesign necessity. They support a concrete storage-path performance diagnosis on this machine, and expose device-state dependence that must be controlled before claiming small scheduling/controller gains. A CUDA-event span or GPU busy percentage alone is not arithmetic utilization, and phase means must not be summed as an exclusive serial decomposition of an overlapped pipeline.

Final replay certificates include `SELECTED_OPEN_COMPARISON_INDEPENDENT_AUDIT.json`, `REALLOCATION_INDEPENDENT_REVIEW.json`, the prefix-specific query/open/device/timeline certificates, both final privileged snapshot directories, and `privileged_lowload_v1_same_run_states_independent_audit.json`. All numerical work in this review was performed remotely on CPU; all completed and anomalous runs remain retained.
