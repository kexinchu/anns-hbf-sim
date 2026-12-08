# Independent native harness review

2026-11-18, native_path_audit. Read-only source review of `native_service.py` and `native_io.cpp`; no numerical run or GPU execution. Line numbers below refer to the first reviewed source (service239 lines, IO194 lines); root may revise concurrently.

**Verdict:** suitable to attempt isolated correctness smoke after build, but fix failure accounting and isolate diagnostic overhead before using performance results to locate a throughput bottleneck. This is an actual GPU+NVMe pipeline, not an HBF model. It is not yet proof of a strongest-compatible ANNS implementation.

## Must fix before performance qualification

### M1. Preserve failed and incomplete runs, and always clean up

`fetch` converts exceptions to `_error` (132), but `consume` immediately asserts (134). `produce`, GPU operations and CPU verification can also raise. Main (234–239) has no `try/finally`, so `finish` and source-identity checks are skipped on failure, completed rows remain only in RAM, and no terminal incomplete artifact is written. The protocol promises all failures remain in denominator, but this implementation instead loses the run. Waiting native jobs may survive until process teardown.

For a failure-free smoke this does not falsify returned results. For qualification, write a terminal `complete=false` record with exception, planned/arrived/admitted/completed counts and completed rows, explicit failed/current request plus pending/active IDs when available. Preserve the schedule before running. Drain/shutdown the Python IO pool before destroying its C++ context; synchronize/release GPU state in `finally`. Do not compute a passing success/QPS result from the surviving subset. It is acceptable to abort and retain an invalid run rather than continue after unknown CUDA corruption.

### M2. Heavy trace work changes the measured serving path

At117–118, `np.savez` writes demand arrays synchronously between descriptor completion and I/O submission. At128–129, each extent's ten fields are converted to a Python dictionary before record gather. Those operations can delay issuing I/O, hold the GIL, and consume the same CPU resources being measured. At160 andafter149, per-query diagnostics also run before slot release and the next scheduled GPU task.

Store bounded raw trace arrays in memory and serialize after the drain, or call the instrumented run a separate diagnostic and compare against `trace=false` under the same arrival/queries/cache state. Add a distinct descriptor-ready→submit/diagnostic interval; currently the phase table206 leaves that gap unassigned while E2E correctly includes it. Preserve raw event buffer bytes before reusing a slot; conversion can occur after measurement. Even event collection has a cost and should be checked against untraced results.

### M3. CPU correctness verification must not be a performance run

Verification152–159 is after `done_ns`, but runs on the single scheduler thread. It allocates a full int32 candidate matrix, sorts CPU keys and touches original corpus pages, delaying every other active query and changing cache/storage state. Therefore `verify>0` affects end-to-end latency/throughput of subsequent requests despite being outside the current request endpoint.

Use `verify>0` only in a distinctly labelled correctness run, require `verify=0` for performance or explicitly invalidate its performance metrics. Warmup also uses request IDs0/1 and invokes verification; reset `ref_checked` with rows or preserve a separate warmup count. Do not report warmup checks as measured-cohort checks.

## Accepted implementation properties

- Shared GPU producer/consumer state is protected by one explicit scheduler, and each produce/consume synchronizes completion before reusing it. IO workers only touch their own host slot. Query q, selected positions, page indices and within-page offsets are saved before GPU arena reuse. Consumer restores its own q and raw records. This resolves the earlier shared-state/alias hazard.
- Slots are not returned until H2D and GPU consumer complete. Current demand resources are allocated before serving; no speculative reads are introduced.
- Live MIQ routing is executed and charged. It returns borrowed cells, but `cells.copy()` correctly retains them. Producer order and mapping use the same actual cells, so position→cell lookup is self-consistent. New route order still needs current-output quality qualification.
- Direct I/O uses O_DIRECT,4096-aligned worker buffers and aligned page/extents. Partial reads/EINTR are handled. The namespace is stripped before file offset calculation. EOF/errors become explicit nonzero errors.
- `gather_records` performs one132-byte memcpy even for crossing records. This is safe **under this caller's contract**: sorted unique page_keys include every crossing successor page, so physical pages p and p+1 are adjacent rows of the staging array. Keep that precondition in tests/API documentation; the function is not generally safe for arbitrary page order.
- Cache is mutex-protected, bounded by payload plus metadata estimate, with fixed allocations. Batch completion and worker writes are synchronized before `io_read` returns. IO events are per-slot and no slot reuse occurs before completion.
- Open-loop arrival timestamps are predetermined monotonic times; scheduler delay becomes admission waiting, not silently shifted arrival time. Window completions and drained-cohort latency are computed separately. Closed-loop startup queries are drained and rows cleared before timed work.
- CUDA event durations are labelled as durations, not synthetic absolute timestamps. Producer event interval includes gaps while host dispatch occurs; it is not a pure kernel-time sum.

## Scope limits and nonblocking improvements

1. **Not strongest runtime yet.** CPU candidate export, `np.unique`, descriptor search/mapping and host gather are known controls to check if they dominate. Existing `DescriptorFrontend_r50k` provides a GPU alternative; native C++ mapping is another ordinary implementation. A CPU-front-end bottleneck in this prototype is not evidence of an intrinsic GPU or storage limitation.
2. **No GPU stream overlap.** One scheduler and stream provide clean correctness and GPU/IO cross-query overlap, but H2D and kernels are serialized. If H2D/dispatch becomes material, a bounded multi-stream/copy-engine baseline is relevant before calling the device saturated. This is a baseline gap, not grounds to fabricate concurrency without isolated state.
3. **No global in-flight read dedup.** The native cache avoids completed read reuse, but two simultaneously missed identical pages may both be submitted. If trace shows meaningful duplicate in-flight reads, include ordinary coalescing before attributing remaining traffic to ANNS. Do not assume duplication is material without evidence.
4. **Memory ledger has a scope.** `host_slot_bytes` omits dynamic per-request arrays, native Job/Requested vectors, Python dictionaries, queues and fixed metadata. Source code6 GB is separate from host mmap/initialization. Record measured RSS and a common host/GPU budget when comparing active slots/cache size. An active8 allocation exceeds active1 by several GB of page staging, even if both fit one declared ceiling.
5. **Native pread is not device-only service.** `read_begin_ns→read_end_ns` is real syscall elapsed time, including kernel/device queueing. `enqueue_ns` is before waiting on the bounded native queue, so start−enqueue includes submission backpressure. Preserve these labels; do not claim SSD controller latency from the syscall timer.
6. **Cache warmup is two requests.** That establishes functional warmup, not a stationary cache population. Report exact warmup and reset policy. A60 s/open-loop protocol is a future qualification; short screens are pilot results.
7. **Quality gate and input identity.** Check actual returned unique/range-valid IDs and current MIQ route quality. Stronger code/center/book binding can reuse complete-build hashes, and immutable input metadata should be checked again at end. Source checks already cover the main imported producer/router files, but imported consumer LOCAL/TOP10 source hashes should also be recorded.
8. **Argument validity.** Reject count≤0, duration≤0, negative rates and unsupported bits/k combinations before allocating the corpus. Otherwise empty arrivals fail aggregation or negative rate can make schedule generation nonterminating.

## Suggested acceptance sequence

Compile/native IO ABI smoke → serial GPU+realIO correctness with CPU integer reference and original-record samples → concurrent correctness with immutable request state → uninstrumented performance screen → paired trace-on/off check → quality-qualified open-loop load sweep with full failures/backlog/drain. Use measured scaling/phase overlap to name the tested bottleneck; do not sum overlapping stage means or convert this NVMe result into HBF throughput.

## Second review: revised service and run_suite.py

Read-only review of the revised service257 lines and suite45 lines. No GPU/numerical execution. The first three findings are substantially addressed:

- Trace NPZ serialization and extent-to-dictionary conversion now occur after the measurement/drain. Bounded event bytes are copied before slot reuse; their remaining overhead is checked by a trace-on/off AB/BA sequence. The new `submit_bridge` phase accounts for descriptor-ready→submission.
- Suite performance phases use verify0; correctness has separate serial/pipeline cases with verify8. Warmup reference count is reset, and warmup rows are retained separately. Standalone closed-loop verify runs still emit numeric timings, so classify those as correctness-only rather than performance points.
- Runtime failure creates complete=false invalid output with expected/completed counts and completed rows, and drains IO before context teardown. This prevents an incomplete run from being presented as a passing point. Retaining the full planned schedule and failed/inflight request identities remains useful; expected count alone is not a detailed per-request failure ledger.

GPU state remains safe under the single scheduler. Every case runs to completion before resetting the free queue and replacing the IO context. Both real warmup requests are drained before clearing measurement state. Persistent GPU corpus/arena may be reused across cases; all query mutable state is regenerated. Cache is genuinely recreated per case, then warmed with the same two real requests. Active slots are restricted by the free queue even though all8 slots and8 query-executor threads remain allocated.

### New must-fix R2.1: idempotent teardown

`NativeIO.close()` destroys ctx without clearing it. Suite23 closes the current IO before constructing replacement27; if replacement construction raises, `engine.abort` destroys the already-freed old context. Likewise suite43 closes the engine before writing the final summary, so a write failure enters abort and closes it twice. Make NativeIO.close idempotent by clearing/checking ctx, and preserve terminal output even if GPU synchronization during cleanup fails. This is a real error-path double-free hazard, not a timing concern.

### New must-fix R2.2: per-case manifest memory fields

Suite35 copies the initialization manifest, whose `cache_cap_bytes` is0 and `io_worker_buffer_cap_bytes` is16 MiB. Case args may instead request256 MiB cache or32 workers. Update these top-level ledger fields for each case; keep the explicit allocation_active_slots=8 and common byte ceiling. `peak_process_rss_kib` is a process-lifetime high-water mark including startup and prior cases, not an independently measured per-case peak; label it accordingly.

### R2.3: first-touch bias must be controlled before selecting fastest config

`Slot.pages=np.empty` reserves virtual memory without touching it. Two warmup queries do not touch every slot, and within a slot only the requested page prefix is written. The early active8 case can therefore pay zero-fill/page-fault costs in native worker memcpy for pages that later cases inherit as mapped. Fixed slot reservation alone does not equalize this physical state.

Prefault all fixed slot page/raw buffers once during recorded startup, or provide an equivalent frozen warmup touching the same capacity before each configuration. Record startup/RSS rather than charging it selectively to early serving cases. This does not invalidate a correctness smoke; it matters for the finite performance screen and trace-on/off comparison.

### Remaining qualification boundaries

- The nine-config screen is one fixed-order64-query development pass. It can select candidates for repeats; it cannot establish significant performance ranking or sustained capacity by itself. Recheck leading configurations with order/arrival repeats before bottleneck claims.
- The suite quality phase measures actual current-output recall on IDs2000 onward. It must be checked against the frozen mean/fraction thresholds; `complete=true` means execution completion, not quality qualification. New MIQ order prevents inheriting old quality labels.
- Rate/duration/count/codec/active CLI validation is still weaker in the driver than in standalone main. Freeze valid invocation values; add guards before corpus initialization when making the harness reusable.
- Each driver manifest records a driver hash, but the service's end-of-run source guard does not include run_suite.py or imported consumer LOCAL/TOP10 source files. Freeze/check those too when producing final artifacts.

Second-review verdict: conditional acceptance for the bounded pilot after R2.1–R2.3 are addressed. No new evidence supports a claim that this is the globally strongest compatible system, and no HBF inference follows from actual NVMe service.

## Final source check: R2 items closed

Read the revised service260 lines and suite46 lines. R2.1 is closed: `NativeIO.close` checks ctx and sets it toNone after destruction, so a failed replacement/final-summary write no longer double-destroys the old native context. R2.2 is closed: the suite rewrites cache_cap_bytes and worker_buffer_cap_bytes for each case and keeps allocation_active_slots explicit. Process peak RSS remains a lifetime/startup-inclusive statistic and must be described that way. R2.3 is closed for the pilot: all reserved page rows and pinned raw buffers are first-touched at startup before serving. The `PinnedMemoryPointer` accounting now uses the buffer protocol's byte size rather than unsupported len().

**Approve the bounded screen only after the separate correctness6_v2 terminal result succeeds.** This review verifies source changes, not that the pending correctness run passed. There are no remaining source must-fixes for this scoped pilot. It does not approve production capacity, globally strongest baseline or physical HBF claims.

Minimal checks after the screen, without expanding baseline scope:

1. For the same codec, confirm per-query candidate-position hashes, final IDs and integer distances are identical across all runtime configurations. Parallelism/cache/gap changes must not change ANN answers. Compare codecs by the frozen quality gate, not equal output IDs.
2. Repeat the leading configuration and one meaningful runner-up at least in reverse order on the same fixed development cohort; if the ranking is unstable, retain both for the load sweep. No need to rerun every configuration grid just to inflate repeats.
3. Retain current trace-on/off AB/BA pairing and check output identity, QPS and phase distributions; any tracing slowdown limits how the detailed trace is used for attribution.
4. Reconcile each query's elapsed arrival→done against its ordered stage timestamps, including submit bridge and the tiny gather→consumer-enqueue gap. Do not sum stage p99s or overlap sums across queries.
5. Attribute IO with the native per-extent trace: queue/admission delay, pread syscall elapsed time, and copy/cache time are distinct. Long `io_thread_start→return` alone does not prove NAND/device bandwidth saturation. Name it the measured storage path until worker scaling, actual bytes/time and queue traces distinguish host submission from device service.
6. In open-loop runs, compare successful completions inside the fixed window, all cohort response times after drain, failures and backlog slope. Short duration/one seed remains a pilot even if its mean phases are clear. Confirm current-output quality before describing the selected configuration as qualified.
