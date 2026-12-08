# Model execution checks — 2026-11-24

**Conditional range-level L3/P3 adapter is usable for the first bounded, serial-GPU closed-loop runs. It is not a calibrated HBF model or complete OCP/AXI implementation.** Existing `anns-hbf-sim/docs/ACCEPTANCE.md` remains `performance_ready = false`. No GPU, remote host, existing simulator source, or existing build directory was modified by this task.

## Existing simulator and build

The existing C++ `SimulationSession` supports online submission and advancement/completion callbacks; `src/anns_loop.cpp` demonstrates a real-address sidecar backing, but is a 256-vector functional IVF fixture, not the six new algorithms. Its synthetic HBM bridge, old command credit frontend and GPU cost assumptions cannot be imported as calibrated performance. There is no ready Python binding for the six-cell runners.

An independent build was configured under this directory's `build/`. CMake's EventLab overlay is confined to that new binary directory. Initial `cmake` lookup failed (preserved `configure.log`); the existing `/private/tmp/anns-sim-build-env/bin/cmake` succeeded. Build and **41/41 CTests passed**, total CTest wall time 25.95 s. See `commands.log`, `configure-retry.log`, `build.log`, `ctest.log`. These tests validate existing functional/protocol fixtures, not hardware performance calibration.

The new `hbf_model.py` therefore reuses the documented mechanism choices and address mapping, **not the entire C++ timing engine**. Exact decimal bandwidth and independent range entry avoid attributing the known MOCS/command-generation throttle to ANNS frontier limitations. It represents page-fragment requests (4 KiB split, 64 B outward charging), not millions of individual wire transactions.

## Independent adapter checks

**13/13 Python tests passed**, including exact rate/rounding, cross-page range accounting, field-derived mapping, cold/hot access, pending same-page merge, same-bank versus cross-bank timing, FIFO versus LRU replacement, receiver backpressure, early/double release rejection, compact lifetime, parent/knowledge timestamps, destination capacity rejection, finite Core/link/local write resources, and conservative versus overlapping sense/Core. A separate `validate_trace.py` reconstructs complete-window request, service, receiver and parent accounting; a deliberately undercharged link event is rejected. Raw test output is in `adapter-test.log`; aggregates in `test_results.json`.

Cancellation is deliberately unsupported in this adapter. A runner must finish and drain issued requests; cancelling cannot create saved service or early buffer reuse. Existing C++ cancellation tests pass, but do not transfer that capability to this abstract adapter. Add and independently test it before studying cancellation.

The default link and aggregate Core and local writer are each **3,000,000,000,000 B/s**. Integer ps durations round upward: a 4 KiB link segment costs 1,366 ps instead of the fractional 1,365.333 ps. This produces a 0.049% asymptotic rate reduction, explicitly retained rather than silently changing bandwidth.

| Cold P3, 32,768 pages | 3 us | 10 us | 20 us |
|---|---:|---:|---:|
| 1,024 banks, analytic loose limit (TB/s) | 1.3981 | .4194 | .2097 |
| 1,024 banks, model achieved (TB/s) | 1.3682 | .4167 | .2090 |
| 4,096 banks, analytic loose limit (TB/s) | 3.0000 | 1.6777 | .8389 |
| 4,096 banks, model achieved (TB/s) | 2.8088 | 1.5648 | .8097 |

The bound is `min(link, local_write, aggregate_core, banks*4096/sense_seconds)`. The model is lower because startup/drain, per-channel Core queues and default bank-hold-until-Core-completion remain charged. 4,096 banks is a resource-expansion counterfactual, not default hardware. All cases stay below their bound. L3 with 100,000 pages achieves **2.9985 TB/s** after both link and local writes; no media latency is charged in L3.

A sliding outstanding-QD test admits the next already-known address after a completion/release (all `known_at_ps=0`), without adding arbitrary command cost. `qd_results.json` preserves QD 1/16/256/1024/4096. L3 reaches 2.9984 TB/s from QD16 onward; P3 rises from 1.354 GB/s at QD1 to 1.349 TB/s at QD4096 for 16,384 cold pages, then 1.379 TB/s for 100,000 pages. These are model self-consistency measurements, not ANNS results or hardware observations.

## Runtime, storage and integration

Local Python overhead measured here: L3 10k pages about 0.10 s and 100k about 1.0 s; P3 100k pages **2.53 s**. Thus one million page segments is roughly 10–25 s of simulator CPU work on this machine, before payload/GPU/search work. This is planning information only; trace logging and machine load can change it. Use bounded algorithm tiles, compact completion records and only designated full-trace windows. Completed `requests` count is zero after compact tests. Peak in-flight request metadata still scales with the tile's segments; no whole-query dataset-sized all-at-once submission is required.

`API.md` is the integration contract. `read_ranges(..., known_at_ps=..., compact=True)` returns logical completion, counters and completion-order address hash. Parent barrier completion works without retaining every request. First `trace_limit` event rows are retained across the model's lifetime; later rows are counted, not saved. A streaming sink can capture specified complete windows. Report the exact sampling scope; aggregate+hash is not a full causal trace.

The receiver defaults to 64 MiB and is separately charged from final tile destination. The destination is an existing budgeted workspace, not a second copy charged twice. Receiver release occurs after charged local write, and never implies GPU consumption. The caller materializes payload only after modeled visibility, executes real GPU work, and advances the logical clock by measured CUDA cost before output-dependent addresses become known. A fixed IVF probe set is known at route completion even if tiles submit later; that admission delay cannot be reported as an algorithmic dependency. The serial tile runner remains an execution control, not a strongest asynchronous baseline.

Local writes use an explicit conditional bandwidth, not A6000 measured GDDR6/HBM. Run .6/3/6 TB/s sensitivity; parent supplies A6000 copy measurements as a separate reference. PCIe functional supply and Python wall time are logged separately and are not HBF service. This mixed model must be called **A6000-compute-driven conditional HBF simulation**.

## Remaining limits and gate

This passes initial algebraic/mechanism self-consistency, not the complete experiment acceptance. No wire/flit/AXI-ID timing, command frontend performance, ECC/fault/write/refresh/FTL, target HBF calibration, asynchronous GPU overlap calibration, or cancellation performance is supplied. The adapter does not verify actual payload contents or a runner's HBM ledger by itself; six-cell runner self-checks must establish those. Per-bank dispatch is FIFO among admitted requests, rather than an optimal scheduling oracle. Buffer contents are internal model state and are not exposed as a free algorithm API.

Proceed with the authorized bounded functional/quality and conditional closed-loop comparison while preserving these labels; do not claim HBF hardware throughput or strongest-baseline completion from this check. File hashes, Python/platform and unchanged simulator acceptance-file hash are in `manifest.json`.
