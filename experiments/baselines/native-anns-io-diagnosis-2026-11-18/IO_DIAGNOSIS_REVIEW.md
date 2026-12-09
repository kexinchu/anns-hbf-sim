# Independent I/O diagnosis review

Reviewer: native_path_audit. Scope: source and existing measurements only; no GPU or large-I/O workload executed by this reviewer. Date: 2026-11-18. This is a pre-experiment review, not approval of unobserved results.

## Decision

Proceed with a small, matched I/O-path experiment. The existing data establish that the current implementation spends most response time on the I/O request-processing/waiting path, and that nvme1 has a severe slow state. They do **not** yet divide that path into host CPU, kernel queueing, controller service, and media service. In particular, neither `pread` wall time nor `r_await` is NAND service time. A faster replacement must first be treated as an implementation improvement, not an HBF-specific residual.

The previous 24.558 QPS closed-loop result is a measured operating point, not stable sustained capacity: the later open-loop run fell to 6.850 completions/s over its arrival window and built a long queue. Keep that run and its recovery in all explanations of throughput.

## Minimal interventions and what each identifies

Freeze the successful 8B/R20k pipeline, candidate/answer semantics, live routing, query IDs/order or offered-arrival schedule, required-page sets, gap=8, maximum extent=64 pages, four active queries, eight allocated host slots, cache budget, and code residency. Keep the existing single GPU scheduler. The old native I/O code already interleaves file0/file1 extents before its shared bounded queue; do not describe the baseline as submitting all of file0 first.

| Comparison | Matched quantities | Defensible interpretation | Important confound |
|---|---|---|---|
| Shared 16 workers vs per-device 8+8 workers | Same extents/bytes and total worker/buffer budget | Combined worker reservation and queue partitioning | Per-device concurrency changes; this is not a pure lock or queue comparison |
| Shared workers with 8+8 device credits vs per-device 8+8 | Same actual device credits and buffers | Better isolates queue/pool organization | Host scheduling and implementation differences remain |
| Best synchronous variant vs io_uring | Same extents, total actual outstanding reads, per-device credits, memory budget | Benefit of asynchronous/batched submission and completion under those limits | Ring capacity is not actual outstanding I/O; deeper device QD is a separate intervention |
| Best path with/without bounded cache, then in-flight reuse if exposure exists | Same total resource ceiling and deterministic warmup | Value of legal temporal reuse | Cache changes actual reads; report hits, bytes and requests rather than claiming a pure submission improvement |

The middle shared-with-credits control is needed only if attributing the gain specifically to queue organization. Otherwise label the first comparison honestly as a partitioning strategy and avoid enlarging the matrix. A small pilot should eliminate broken or clearly dominated paths before longer matched repetitions.

All queries require both files. Per-device isolation can keep the fast device supplied while leaving whole-query completion constrained by the slow device. A flat query QPS result does not by itself show that isolation failed; inspect fast-device completion latency, outstanding reads and time when that device has ready work but no submitted work.

**Submission trap to review in new code:** two queues alone do not remove head-of-line blocking if one caller alternates disks and blocks enqueueing a full slow-device queue before it can feed the fast queue. Use bounded pending work and nonblocking eligibility across both queues, or explicitly accept and measure that residual. Do not solve this with unbounded queued jobs or an uncharged second copy of per-query buffers.

## Timing contract

Use one monotonic clock and retain wall/monotonic anchors for kernel-log alignment. For each extent record ready/planned, enqueue-attempt, queue-accepted, worker-or-submitter start, submission boundary, completion observed and copy finished. For batches add planning/cache lookup time, time blocked obtaining queue/device credits, total completion wait, and process/thread CPU deltas. Record per-device requested pages, actual read bytes, requests, cache hits, outstanding counts and all errors.

- Queue-attempt → accepted isolates caller backpressure; accepted → worker start isolates application queue residence. The old timestamp before the bounded-queue wait combines both, so retain its name only as a combined interval.
- For synchronous reads, start/end around `pread` is syscall wall time, including kernel work and blocking. CPU-clock deltas help quantify CPU consumed by that calling thread, not pure device service.
- For io_uring, distinguish SQ preparation, `io_uring_enter` duration, returned submissions, outstanding submitted reads, CQ arrival/observation and completion copying. An SQE added to userspace memory is not necessarily submitted. Completion-observed time includes polling/reaping delay.
- `CLOCK_THREAD_CPUTIME_ID` measures CPU consumed by the thread. Subtracting it from elapsed time leaves blocked and descheduled time, not an identified device-service interval. CPU work on io-wq or interrupt/completion paths may fall outside the measured submission thread; retain whole-process and system CPU counters as complementary, imperfect evidence. [Linux CPU clock contract](https://man7.org/linux/man-pages/man2/clock_gettime.2.html)
- Sum CPU time across threads to report CPU demand per completed query. Do not sum overlapping extent wall times and compare that sum with query latency. For critical-path accounting use each query's interval union and its last required completion.
- `/proc/diskstats` offers aggregate requests, bytes, in-flight and accumulated waiting; concurrent requests cause accumulated time to exceed elapsed time. It cannot supply a per-query CPU/kernel/device split. [Kernel block statistics semantics](https://docs.kernel.org/block/stat.html)

Exact separation of application submission, block-layer queue residence and issued service requires request-correlated block insert/issue/complete tracing or equivalent permitted observability. Privileged tracing is unavailable in the present environment. Even issue→complete covers controller/firmware/media together; it does not expose NAND sense. Report the unidentifiable remainder as **kernel/device waiting**, rather than manufacturing a three-way partition from wall-minus-CPU arithmetic.

Timing itself must be checked: bounded event storage, deferred serialization, dropped-event count, and a short trace-on/off reversal under similar device state. If telemetry scanning becomes long, preserve its actual collection interval rather than treating every sample as an instantaneous 1-second snapshot.

## nvme1 slowdown: causal claim ladder

1. Reconfirm physical-device mapping, model/firmware, PCIe link, device state, raw-file location, and extent-to-device mapping. Record readable thermal thresholds and counters, errors/resets, runtime power state, and external process I/O alongside each run. Permission failures remain evidence gaps.
2. Run the actual pipeline with synchronized per-device I/O, temperature and system telemetry. A slow interval accompanied by high device outstanding work and rising read latency establishes a storage-path slow state. It does not alone distinguish thermal limiting, firmware behavior, link issues or kernel interference.
3. A short replay of the **recorded real extents**, retaining both device streams and the declared concurrency, can test whether the slow state survives removal of GPU/candidate work. Label this an I/O diagnostic, not an ANN end-to-end result. Replaying disks sequentially alters contention and history and is not an equivalent control.
4. A thermal explanation needs threshold/state-transition or throttle-counter evidence and repeatable state association; temperature correlation alone is insufficient. Missing kernel errors do not exclude internal firmware causes. Do not call the cause GC, thermal throttling or PCIe degradation without discriminating evidence.
5. If current permissions cannot identify the root cause, stop at the measured slow-state diagnosis and list the missing observation. Do not block useful matched implementation comparisons, and do not imply the cause has been found.

No device writes, protection changes, forced overheating, reset, firmware changes or aggressive unrelated stress are needed for this study.

## Matched repeats and invalidity rules

Record before every case: temperature and alarm state, elapsed time since preceding device load, preceding case/bytes, queue drained state, cumulative device read/write counters, external I/O, source/config hashes, and actual allocated memory. Match warmup and cache reset explicitly. Fixed host budget includes native worker/ring buffers, cache data and metadata, per-query slots, trace buffers, and any duplicate shared-page storage. Distinguish reserved capacity from active use.

Use reversed or ABBA ordering of the surviving methods and retain both normal and slow-state repetitions. Cool-start and sustained-load are separate strata. Predeclare readiness/conditioning criteria before seeing performance; do not delete hot or slow runs after outcomes. A gap between runs is not proof that device state reset.

For finite closed-loop comparisons require the same candidate and top-10 outputs (or the already documented exact tie policy), same expected query count, successful reads, and unchanged recall. For offered-load tests use the same seeded arrivals, preserve arrival lateness, count completions during the arrival window separately from drain throughput, report pending work at the window end, and retain all eventual responses. A run with long but correct responses is valid. Only execution/correctness/instrumentation failure makes it invalid; preserve the artifact and reason.

Changing algorithm/code width, candidate count or probing in this diagnosis would confound the I/O-path intervention. A later quality-equivalent algorithm comparison remains separate.

## Strong compatible baseline: priority and limits

The strongest currently tested combination is compressed GPU candidates + exact GPU rerank + actual dual-NVMe reads + bounded asynchronous host workers + cross-query overlap + extent coalescing. It is not a claim of globally strongest ANNS or even of fully optimized storage software.

1. First retain coalescing while testing queue credits/partitioning and batched asynchronous I/O. Match requested extents to distinguish fewer syscalls from reading more or increasing QD.
2. Retest bounded cache with the surviving path using the same 256 MiB budget and declared warmup. A prior small finite-order miss does not prove caching is universally useless. Report useful-page hit rate and saved actual requests/bytes. Gap pages count as cached only if retained, charged and subsequently hit.
3. Before implementing in-flight deduplication, quantify page overlap among **simultaneously live** queries and requests that are still eligible for reuse. Total repetition over the whole workload is not the available saving. If exposure is material, the final strong comparison should combine it with cache and coalescing; if negligible, document the bound instead of building an elaborate new mechanism.
4. Dedup ownership must use namespace + immutable snapshot + page, preserve every consumer's completion/error semantics, and prevent reclamation until all dependent consumers finish. Never enlarge a read already submitted; a late consumer may attach only to already-covered bytes. Include metadata and fanout-copy cost in the budget. Shared cancellation must not free another consumer's storage.

A request for "strongest compatible" is not satisfied by leaving these ordinary controls unmeasured and then attributing the residual to HBF. Conversely, one need not implement every possible ANN algorithm to diagnose this already measured pipeline; state the scope precisely.

## HBF boundary and decision after results

NVMe syscall amortization, software queue locking and this SSD's long slow state are not evidence of an HBF bank-buffer limitation. Coalescing's measured request-count/byte tradeoff motivates examining request geometry, but does not establish HBF sense savings or novelty. A subsequent HBF claim needs the same real candidate dependency trace, specified bank mapping and legal buffer lifetimes, a calibrated supply model or hardware, and the strongest compatible caching/scheduling mechanism for that model.

After matched testing, make one of these bounded statements:

- CPU demand falls and throughput rises at equal device request geometry/concurrency: host request processing was a material removable cost; quantify the new remainder.
- Device partition improves fast-device service but the slow disk still controls query completion: cross-device coupling is present, while physical slow-state cause remains separate.
- Normal-state optimized throughput still has dominant kernel/device waiting and the slow state persists: this pipeline remains storage-path limited, without claiming NAND or HBF causality.
- Remaining overhead is covered by ordinary compatible methods or the proposed HBF mechanism has no measurable room: stop that proposed mechanism. Preserve the explanatory measurements and applicability boundary.

## Source review status

Inspected the old native I/O baseline, the initial `raw_uring.hpp`, and `device_telemetry.py`. This document does not certify the unfinished asynchronous backend or its driver. Final review must check outstanding-I/O lifetime on errors and destruction, partial submit/short-read handling, queue credit release, complete/drained run status, buffer accounting, and source hashes against the actual executed binary.

### Optional privileged collector: initial source review

`privileged_collect.py` was inspected but not run. The specified command is Get Log Page opcode 2, SMART log 2, 512 bytes, NSID all, RAE set; the 72-byte ioctl structure and parsed SMART offsets agree with the Linux NVMe structures. No reset, format, firmware update or Set Features operation appears in this script. Opening the device read-only alone would not establish this; the audited command fields do. [Linux NVMe SMART layout](https://raw.githubusercontent.com/torvalds/linux/v6.8/include/linux/nvme.h)

Before asking the user to run it, fix or explicitly narrow these issues:

1. **Collector lifetime:** default SIGTERM terminates Python without its `finally`, potentially leaving the separate bpftrace process group running as root. Handle SIGTERM/SIGINT by setting a stop flag, bound the loop, and always stop/reap the process group. Cover file/open/Popen failures and write a final status. A hard SIGKILL cannot be handled; an independent child lifetime bound is preferable.
2. **Merged request identity:** clean `@insert` for `block_rq_merge` requests. Otherwise a merged/freed request can leave an old insertion timestamp which a reused pointer with direct issue incorrectly consumes. Linux 6.8 defines that event for the request merged into another request. [Linux block tracepoint contracts](https://raw.githubusercontent.com/torvalds/linux/v6.8/include/trace/events/block.h)
3. **Requeues:** the initial code deletes `@issued` at requeue. Its later issue→complete sample therefore measures only the final attempt and loses time before requeue. Record discarded-attempt duration separately, or maintain first-issue/attempt accounting. Do not report the current histogram as all issued waiting.
4. **Interval aggregation:** printing and clearing active maps is not an exact, atomic five-second partition. Prefer cumulative sum/count/max maps and cumulative histograms, printed periodically without clear; derive approximate interval counter deltas with documented collection boundaries. Preserve missing-insert, overlap, partial-completion and requeue counts and outstanding/censored requests at shutdown.
5. **SMART status and time:** negative ioctl return is a syscall errno; positive return is an NVMe status, not an errno from a possibly unrelated prior call. Preserve these separately. Add per-device read start/end times: two controller requests can span different instants inside one row, especially when one is slow.
6. **Coverage and readiness:** trace all read requests on major 259 only if that broader device scope is intentional; save minor→device mapping and external activity. A successful Python process does not prove BPF attached. Record BPF readiness/exit status and stderr before interpreting the absence of events. Record instrumentation startup/shutdown as censored boundaries.

The inspected raw tracepoint argument order and remaining-byte accounting agree with the Linux 6.8 completion contract. These are device-wide request distributions, not application-query-matched block traces. Aggregate insertion→issue and issue→completion distributions cannot be subtracted from each query's I/O envelope to manufacture a precise per-query residual. Even after fixes, issue→completion is a driver/device completion proxy, not NAND sense time.

### Backend/service review, round 2

Source reviewed: `native_io.cpp`, `raw_uring.hpp`, `native_service.py`, `run_diagnosis.py`, `IO_BACKENDS.md`. The caller reports real-GPU eight-query correctness checks for all three backends; this reviewer has not independently executed them or treated them as performance evidence.

**Fix before a sustained performance claim:**

- `native_service.py` fetch currently copies and retains every extent's 128-byte detail and 80-byte event record until `finish`, regardless of `trace`. At roughly 1,000 extents/query this is about 208 KB/query, approaching a GB for several thousand arrivals, beyond the fixed slot/cache/worker ledger. `demands=True` additionally retains candidate and page arrays for every query. Bound retained diagnosis samples, or explicitly budget the maximum cohort storage and expose recording-on/off controls. The copying is inside the measured gather envelope and can bias alternatives with different extent counts. Current `trace=False` does not disable detailed native instrumentation and is not a valid instrumentation-off comparison.
- Add `raw_uring.hpp` to the service source hashes and snapshot. It contains substantive runtime implementation used by `native_io.so`; hashing only the cpp and library is insufficient to reconstruct its source. The CPU-only certificate already includes the header.
- The direct `native_service.py` CLI lacks `backend`, `inflight`, and `demands` arguments read by Engine and also fails to reset `io_details` after warmup. The suite driver supplies/resets them correctly. Either fix the standalone entrypoint or explicitly disallow it; otherwise a direct invocation fails or contaminates warmup accounting once defaults are patched.
- Preserve failed runs at an outer process boundary. Native ring fatal errors use `abort()` and cannot enter Python `Engine.abort`. An external launcher should save exit status/signal and mark incomplete artifacts invalid. Missing `results.json` must never be interpreted as a missing/uninteresting case.

**Interpretation fixes:** rename per-disk `credit_ms` to eligibility-to-admission, which includes earlier work in the same caller, mutex acquisition and queue backpressure. The actual caller `credit_wait_wall_ns` measures only the condition-variable wait and is not split by device. `caller_cpu_ns` contains build/submit/drain CPU, while submit contains credit CPU; these are nested, not additive. Worker fields omit general worker queue/dispatch bookkeeping and clock-sampling cost, so their sum is a measured subtotal, not all native CPU. Process user/system CPU is the complementary cohort-wide measurement. io_uring per-request CPU shares are batch allocations, and zero read_cpu fields do not imply zero I/O CPU.

The copy/cache loops are now separate in C++, making their timings additive; update the service's stale `cache_put is inside copy` scope text to match the executed source. The `gather` host envelope still includes post-I/O metadata conversion/copying before the actual gather call; report this or split `io_recording` from gather.

**Observed improvements accepted:** latest source uses per-queue `cv[q]` and `notify_one`, avoiding wake-all degradation of the shared baseline. Independent availability checks let a caller feed the fast queue while the other queue is full, resolving the earlier submission trap. Actual read slots—not rounded ring capacity—bound I/O concurrency. Partitioned pread and partitioned io_uring share the same 8+8 reservation at depth 16; comparing those two is cleaner than describing shared→partitioned as pure queue isolation. Shared→partitioned still changes reservation and possible per-device depth.

**Suite interpretation:** depth-16 backend comparisons are matched controls; depth-32, cache-size, extent/gap and active-query changes are capacity/parameter tuning under a ceiling. Keep them separate in results. The screening suite varies more than the minimal diagnosis and uses only 64 queries; select survivors and perform longer reversed repeats under recorded device state, rather than interpreting its fastest point as sustained capacity. Exact candidate/page hashes, top-10 IDs/distances, counts and quality need an explicit cross-case check; recording hashes alone does not enforce equality. The existing process CPU scope correctly includes full cohort/drain before serialization, so do not divide it by arrival-window completion count when drain is substantial.
