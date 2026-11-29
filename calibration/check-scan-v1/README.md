# Full-scan CHECK implementation optimization

This change removes temporary expected containers in the Device stage and Host
terminal-membership oracles. Their source maps/sets and indexed maps/sets have
identical ascending ID order, so a merge-style scan checks every matching source
entry's key/pointer and rejects premature end or extra entries. No oracle result
is cached, no source item is skipped, and no CHECK build becomes an indexed-only
build. Stage iteration previously called the same pure CHECK routine twice for
begin/end; it now binds the validated directory once before the same traversal.
Eligibility, stage transitions, callback order, simulation timestamps, link bytes,
arrival, sense latency and acceptance criteria are unchanged.

Validation includes actual compiled production mutations: original three Device
faults plus same-cardinality wrong-ID and wrong-pointer faults; five Host faults
including missing terminal insertion and stale terminal entry after retry. All
must be rejected. Six Host CTest suites and the independent mechanism oracle cover
retries, incremental input, FIFO/LRU quiescent phases, bank exclusion/overlap and
finite Core Channel serialization. These tests do not establish physical timing.

`protocol.json` was saved before the paired executions. Both 256B cases use the
entire frozen 24,704-parent long input. The 4KiB pairs use its first 2048 parents
at the same QD128 and initialized footprint. This is a bounded execution-cost
and exact-trace differential, NOT a substitute for the incomplete 24,704-parent
4KiB CHECK experiment. Its full-curve gate stays false. CPU wall times are single
sequential observations without a speedup confidence claim. The six additional
small traces use the existing frozen differential generator.

The before binary is the existing immutable ebb41e8-era CHECK build (its hash is
recorded). Later 28f1364 hardened input parsing; valid trace behavior had already
been cross-checked. `source_baseline` denotes the current worktree base commit,
not the commit that compiled that older binary. After uses the current wrapper
and new oracles. Both are Debug, -O2 -g, FCFS=CHECK, Device=CHECK. Full stdout and
stderr (including device-event count/digest) must match exactly for every pair.

CI of 0d664b3 failed in full-library sanitizer execution, with two subprocess
wall-clock timeouts: online f32-768 at 300s and per-job-query f32-768 at 90s.
The original log is retained. The workflow now compiles the entire sanitizer
library with -O1, retaining ASan/UBSan, frame pointers, debug symbols, Device
CHECK, inputs, independent expected outputs, and all original timeouts. No
NDEBUG or fast-math is introduced. Linux revalidation uses the same instrumentation
and current generated overlay, without GPUs. This addresses execution cost;
it does not recalibrate simulated time or prove that every future CI host meets
a wall budget. New GitHub CI remains a separate live result after push.

All performance/calibration gates remain closed. No new OCP timing or HAVEN
hardware claim is made; the normative/model boundaries in existing source-ledger
documents are unchanged. No parameters were fitted to these verification traces.

The first wrong-ID/pointer fault-injection attempt changed an inline header while
replacing only one library object. That left a possible cross-translation-unit
ODR ambiguity, so it is retained only as superseded evidence under
`initial-header-mutations/`. The counted `device-mutations/` results instead
inject both faults into device_driver.cpp after the normal Ingress transition,
without changing any header. All five source-only mutants are rejected.

Linux full-library ASan/UBSan revalidation passed the original online payload
script (three layouts, eight negative checks) and per-job batch script (nine
positive configurations, 21 negative checks). The archived 30 batch stdout/stderr
pairs are byte-identical to the prior sanitizer archive. Compiler flags, binary
hashes, instrumentation symbols, exit status and raw outputs are retained under
`linux/`. This validates these CPU execution paths, not HBM hardware timing.

The existing late-output/status/digest differential contract was rerun and passed
(`window-audit-ctest.log`). It continues to reject the actual archived 1800s
4KiB timeout as a full result, even though its observed prefix matches.

`small-diff/` uses legacy labels `scan`/`index` from the reused harness; in this
experiment both binaries have FCFS=CHECK and Device=CHECK, before versus after
the implementation change. These labels do not mean a physical independent
model. The independent model evidence is in `mechanism-validation/`.

## Completed paired results

| Mode | Bytes | Requests | CPU seconds before | CPU seconds after | Trace/digest |
|---|---:|---:|---:|---:|---|
| service-v2 | 256 | 24704 | 14.338 | 10.594 | exact stdout/stderr |
| service-v2 | 4096 | 2048 | 356.786 | 254.225 | exact stdout/stderr |
| payload-v3 | 256 | 24704 | 15.030 | 11.118 | exact stdout/stderr |
| payload-v3 | 4096 | 2048 | 366.101 | 250.661 | exact stdout/stderr |

All four pairs completed. The original full 4KiB long-run and external
calibration gates remain false. The runner completed without a timeout; its
simple subprocess timeout path does not archive partial output and is not a
replacement for the existing failure-preserving long-run runner.
