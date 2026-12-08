# Invalid attempts and retained outliers

Startup-only attempts, excluded from performance and quality:

- `smoke_serial_v1`: `frozen_miq_router` was a local source-only artifact and absent from the remote original project. Failed at import, before query execution. Copied it and consumer dependencies to the isolated experiment directory; original project source remained unchanged.
- `smoke_serial_v2`: CuPy's rounded pinned allocation was viewed without a payload count, causing reshape failure before serving. Fixed `np.frombuffer(..., count=k*132)`.
- `correctness6_v1`: memory ledger tried `len(PinnedMemoryPointer)`, unsupported by CuPy. Failed during initialization. Ledger now uses the full buffer view's byte count.

Correctness-only runs, deliberately excluded from performance comparisons:

- `smoke_serial_v3`: two actual queries, CPU exact rerank and original-vector record spot checks passed. Diagnostic verification runs after each result and blocks the scheduler, so throughput is not a valid timing point.
- `correctness6_v2`: eight serial and eight pipelined queries; CPU exact/top10 and sampled raw ID/vector identity passed. Per-query results match across the paths. CPU verification contaminates the other queries' queueing; do not promote those latencies to performance evidence.

Retained valid performance outlier:

- `refine8_v1_a4_w16_g8_e64_rep0`: 2.137 QPS and p99 15.782 s, much slower than other repeats. Mean storage-path interval was 1859.558 ms versus mean response 1869.214 ms; candidate production and consumer envelopes remained about 1.168 and 0.841 ms. This run is retained, not removed as an invalid repeat.
- The same suite's physical telemetry includes high `nvme1n1` read-await values (maximum 59.73 ms after excluding the since-boot sample). This log lacks per-sample timestamps, so it cannot pinpoint individual queries or establish GC, throttling or a specific hardware failure. Later open-loop runs use timestamped iostat plus monotonic/wall anchors. No such root cause is invented.

Correctness, configuration screening, repeat/outlier, larger quality cohort, instrumentation perturbation and open-load points are reported separately. A complete JSON is not by itself a quality pass or a stable-throughput guarantee.

Retained sustained slow open-load windows:

- `load8_v1_load35_seed20261120`: 6.85 completions/s inside the 60 s arrival window; all-arrival p99 144.948 s; 1,720 requests unfinished at window end. All arrivals eventually completed with unchanged answers.
- `load8_v1_load20_seed20261120`: 6.95 completions/s; p99 148.534 s; 759 unfinished at window end; full drain retained.
- Timestamp-aligned telemetry and per-query intervals locate the long slowdown in the storage service path, with nvme1 elevated read-await and low throughput while GPU activity falls. The concrete internal SSD cause remains unknown. These are valid measurements of this deployment and are not removed as invalid runs. Earlier normal windows do not establish stable 20–25 QPS service capacity.
