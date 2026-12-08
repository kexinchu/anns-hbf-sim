# Independent privileged-trace semantics review

Scope: read-only inspection of the running `privileged_20261118T231642Z` output and saved collector, plus CPU calculation of clock-calibration bounds. No running collector, raw output, workload or settings were modified. At inspection time the new 240-second `privileged_repro_v1` workload was still running; this document is not its result audit.

## Provenance and readiness

The running collector's log contains `Attaching 8 probes...` and `BPF_ATTACHED_READY`; stderr was empty at inspection. This verifies successful attachment and subsequent block-event output, unlike the prior failed collector. It does not alone prove complete event coverage or absence of probe overhead.

Both source versions are now preserved locally and remotely:

- `privileged_collect_v1_snapshot.py`: SHA256 `a93dfbfb5df0f64f93bc2fe4c029cd5275e84e9087d6dc7b72e66eb68dbecfd2`. Reconstructed by reversing only the two pointer-condition casts, then checked against `privileged_20261118T231355Z/meta.json`.
- `privileged_collect_v2_snapshot.py`: SHA256 `6737d9dd9ff13e9ba462a789812e8edff3b04d3b6237c87b3c3641dd4ad91aa5`, checked against the running collector's metadata.

The initial failed collector remains useful SMART/process evidence, but supplies no valid block trace. Replacing its source file could not change its already-loaded BPF program; the new collector is a distinct evidence source.

## Clock correction

Raw BPF `MONOTONIC_NS` labels are misleading: this bpftrace uses default `nsecs`, which selects **CLOCK_BOOTTIME**. Python and native serving timestamps use **CLOCK_MONOTONIC**. The former includes suspended time. Keep raw logs unchanged and apply the explicit conversion in derived analysis. [bpftrace clock semantics](https://bpftrace.org/docs/0.21)

For each saved bracket, define `L = boot − mono_after` and `U = boot − mono_before`. The 20 brackets in `privileged_v2_clock_calibration.json` have common intersection:

```text
boot − monotonic ∈ [79,319,422,265,863, 79,319,422,265,966] ns
intersection width = 103 ns
```

Thus convert a BPF timestamp `b` to Python monotonic interval `[b−U, b−L]`; using the interval midpoint gives an approximately 79,319.422266-second subtraction. This is a calibration bracket, not a 103-ns accuracy guarantee for all event collection or map output. Repeat the bracket after the workload and check offset consistency, since suspend would change the relation. BPF durations measured within one uninterrupted operation need no constant-offset correction, but BOOTTIME includes any intervening suspend.

The timestamp printed by the interval probe is captured in BPF; the associated maps are read asynchronously afterward. Calibrating clocks correctly does not make those maps atomic snapshots at that printed instant. Wall-time mapping uses the measured Python wall/monotonic anchors, with their own collection uncertainty. Do not subtract the 79,319 seconds twice or align raw BPF boot timestamps directly with Python query timestamps.

## Event meanings and missing coverage

| Field | Supported meaning | Unsupported interpretation |
|---|---|---|
| `queue_n` | Number of issue events that found a recorded insertion for the same request pointer | Number of all block requests, or all requests that experienced any kernel wait |
| `queue_sum_ns` / `queue_us` | Recorded insert→issue intervals for that subset | Full kernel submission-to-driver delay for every read |
| `no_insert` | Issue events without a matching saved insertion | Proof that the request had zero queueing or bypassed every kernel delay |
| `driver_n` | Fully accounted completions for currently tracked issued attempts | Application extent count or unique original requests when retries/requeues occur |
| `driver_sum_ns` / `driver_us` | Issue→final observed completion of those attempts | Pure NAND sense time, complete per-query I/O time, or isolated firmware time |
| `partial` | Partial-completion events before tracked remaining bytes reached zero | Extra independent device requests |
| `errors` | Error-bearing completion events for tracked attempts | Necessarily a count of unique failed requests |
| `requeues` / `requeued_attempt_ns` | Requeue count and time spent in discarded issued attempts | Full delay from first issue through requeue residence and eventual final completion |
| `overlap` | New issue overwrote an already-tracked issue for the pointer | Harmless noise that can be ignored without checking |

During the inspected prefix `queue_n` was absent and `no_insert` approximately tracked `driver_n`, allowing for outstanding operations and asynchronous snapshots. This is compatible with issue paths lacking an insert event; **kernel queue time remains unobserved**, not established as zero. A future graph must not draw a zero-height kernel-queue component from that absence.

Partial byte accounting and deletion at final completion avoid counting each partial as a whole request. Requeue duration is preserved separately, but the next issued attempt is newly timed; request-total end-to-end delay across attempts is not retained. If overlap/requeue/partial/error counts become nonzero, report them and revisit exact duration interpretation. Merged requests have insertion state removed, preventing stale timestamps from being reused as valid queue samples.

Issue and completion are paired by request pointer, not application extent. The trace filters read operations on major 259 and keys aggregates by disk minor; preserve the contemporaneous minor→disk mapping. It is device-wide and not PID/query-filtered. A logical extent can split into multiple block requests; multiple application operations may also be merged. Cross-layer counts are therefore not interchangeable.

## Aggregation limits

Cumulative maps avoid the previous clear/print race, but printing is still by reference. Sum and count maps printed in sequence can represent slightly different instants. Their deltas support coarse interval statistics when counts are sufficient, not exact five-second windows. Use guards around serving boundaries and keep the raw snapshots. Do not attribute pre-serving metadata reads to the serving window. Empty intervals have no defined latency mean. Cumulative maxima cannot be subtracted to recover interval maxima; histograms supply coarse buckets rather than exact p99 values. [bpftrace map-print semantics](https://bpftrace.org/docs/0.21)

The collector clears outstanding identity maps at END without exporting their cardinality or ages. End censoring is therefore acknowledged but not exactly counted. Stop only after workload drain and obtain a final quiet snapshot where practical. Map-update helper failures are not fully diagnosed by this invocation; empty stderr is not proof of lossless accounting. Compare broad issued/completed counts with diskstats and check all anomaly maps, while retaining differences due to boundaries, splitting, retries and external traffic.

BPF aggregate durations cannot be subtracted from individual query envelopes. Even aggregate native-completion mean minus block-issued mean compares different populations/units and is not a valid scheduler-overhead estimate without matching requests. What becomes possible is temporal agreement: a slow window at both native completion and issued-block completion supports delay after driver issue; normal issued completions with slow native observations points toward other portions of the path, subject to request-population matching.

## Process I/O attribution

`/proc/PID/io` includes a process and its waited-for children. When PID 1 or another parent reaps a child, its cumulative counters can increase because past child I/O is accounted there. That jump is **not evidence of concurrent new external traffic** and must not be added to the child's earlier counters as fresh bytes. [Linux process-I/O accounting](https://man7.org/linux/man-pages/man5/proc_pid_io.5.html)

Use `(pid,start_ticks)` identity, record process exit/reaping and avoid summing snapshots indiscriminately across parent/child transitions. A process appearing with a large existing counter does not imply all those bytes occurred during the last sample. The current stream does not retain PPID, so exact lifetime/accounting reconciliation may be incomplete. `rchar` is not physical disk bytes; device-level read_bytes remains the completion-side denominator. Absence of a conspicuous nonbenchmark process delta is supporting evidence, not proof of exclusive device ownership.

## Claim ladder after the workload completes

1. **Available now:** successful privileged trace attachment; calibrated relation between raw BPF and serving clocks; request-level driver-issue/completion distributions; readable SMART and current feature settings.
2. **Available if a slow window reproduces and aligns:** whether slow completion is already present between issue and completion, as opposed to existing only in the application/native waiting path. This narrows location but does not identify firmware/media cause.
3. **Still conditional:** whether an exposed thermal transition counter, critical warning, error count or power-setting fact temporally supports a specific mechanism. A current APST configuration does not reveal instantaneous or historical autonomous state.
4. **Not available from this collector alone:** exact full CPU/kernel/device additive decomposition, per-query kernel wait, NAND sense latency, bank-buffer hit rate, proof that old firmware caused the slowdown, or a transferable HBF performance prediction.

If no slow window appears during the new workload, report normal traced behavior and the limited duration. Do not retroactively explain or invalidate earlier observed slow states. Root access improves observability; it does not remove the need for a discriminating occurrence and matched intervention.
