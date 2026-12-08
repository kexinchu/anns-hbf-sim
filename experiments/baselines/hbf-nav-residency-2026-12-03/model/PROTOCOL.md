# Trace-based HBF scope and pending evaluation

This is a conditional model, not an HBF measurement or calibrated end-to-end simulator. Numerical analysis runs only on the authorized remote servers. `trace_bounds.py` deliberately does not produce HBF latency, QPS, or p99 predictions.

## Inputs and safeguards

Use a fresh trace pass for each actually executed arm at its calibrated operating point. Do not reuse the page-only trace for an arm that changes navigation. The query slice, index, precision, memory budget, recall gate, driver hash, cache-set hashes and pivot files must be retained. Trace collection is separate from trace-off endpoint measurements and the optional CUDA-event diagnostic pass.

Current common arms use the native one-record-per-4KiB-page backing. Node `v` is physical page `v+1`; header page zero is not queried. Navigation and terminal raw requests share this namespace and the same static record cache. The script rejects packed raw backing, which requires a different layout contract. This prevents double-counting graph and raw as disjoint pages. Static caches may nevertheless deliver the same uncached page twice; those are real deliveries in the current implementation, not an inherent HBF requirement.

Enable `BC_GATE_TRACE`, `BC_NAV_WAVE_TRACE` and `BC_PHASE_TRACE` in the trace pass. Host phase timestamps identify whether a request belongs to navigation or deferred raw refinement; they do not supply simulated HBF arrival times. Trace-local query IDs must be combined with the command's source-query offset. A legacy parent-chain fallback is published only if it exactly matches navigation counters; missing classification never silently becomes a zero dependency chain.

## Outputs that are defensible now

- Actual external 4KiB deliveries, unique external pages, navigation versus terminal deliveries where classification passes, and their hashes.
- Actual native host control waves, waves containing an external miss, and per-query external demand chains. These are different quantities. An adjacency hit still traverses the native host controller.
- Fixed-delivery link work floor: delivered bytes / bandwidth. It assumes the existing delivery contract, without a new multicast, coalescing or retention algorithm.
- Cold unique-page bank work floor: `max_b(unique external pages mapped to b) × sense latency`, assuming a 4KiB sense unit and one serial sense engine per bank. A warm variant grants the configured number of arbitrary initial resident pages per bank.
- Frozen host-enqueue-order per-bank LRU sense counts. This is a conditional cache diagnostic, not an assertion that a different hardware schedule preserves that order.
- Additional no-reuse bank and chain floors, prominently conditioned on every external demand incurring a new sense and demand-only operation. These are not general lower bounds with reuse or prefetch.

Defaults are 3 TB/s decimal, 128/512/4096 banks, 0/3/12/30 microsecond sense and two buffer slots per bank. These are sensitivity assumptions, not established hardware specifications. In particular, 512 banks and 12 microseconds are not fitted to the desired bottleneck switch.

## What this does not establish

Summed CUDA-event intervals across concurrent contexts are not a non-overlapping GPU activity timeline. Host observation times include CPU scheduling and PCIe supply. Neither permits reconstructing HBF/GPU critical-path overlap. Do not replace PCIe time with bytes/3TB/s, multiply host intervals by a factor, or add summed GPU stages to the bank replay and label the result HBF E2E.

The old `hbf-gemm-sense-2026-11-23/bank_model.cpp` uses modulo mapping, 16 channels and two LRU slots, retains a bank's busy state through payload transfer, and has an uncalibrated credit contract. Its global `bm_wait` interface does not directly represent independent next-wave releases from the current multi-context native controller. Reusing it unmodified would silently impose scheduling assumptions. Calibrated device semantics and per-context compute/ready dependencies are needed before E2E prediction.

## Allocation confound and required controls

At the diagnostic predicted record capacity 300,000 and adjacency capacity 65,536, ordinary hot adjacency is completely covered by the record-cache prefix. The unconditioned tail set overlaps only about 64.2%; its apparent improvement may simply come from covering extra nodes. This is not criticality evidence.

Before calibration: probe the actual per-arm footprint; fix equal adjacency K and common legal record-cache M for hot versus critical; freeze the same record set P; select residual-hot adjacency from the frequency ranking excluding P; train the critical objective on misses remaining after P. Bind each selected set to the SHA of P, M, K and the training trace. The page-only allocation can use its own larger legal M. Pivot arms need rankings learned from their actual pivot paths.

A max-per-query miss proxy also differs from current native external waves: each context advances up to 32 queries by one step per control wave. On fixed paths, sum the indicator that any active node at each position is outside P union adjacency cache, separately for each actual query group. A hit does not allow that query to run ahead within the same native wave. Use this exact controller objective as a negative control; do not name a different proxy 'measured criticality'.

Still missing strong combinations: compact physical adjacency pages, dynamic retention/LRU, and continuously cache-first navigation. The present static full-record comparison is a controlled mechanism study, not a claim to dominate all existing combinations.

## Invocation (remote only, after the final trace exists)

```sh
/home/kec23008/miniconda3/envs/gpu-anns/bin/python /home/kec23008/hbf-nav-residency-2026-12-03/model/trace_bounds.py --case /path/to/validated-trace-case --out /path/to/new-bounds.json
```

The script refuses an existing output path and checks completed outputs, index size, trace copy accounting, navigation conservation and wave accounting. No final-workload numerical model has been run at the time this protocol was written.
