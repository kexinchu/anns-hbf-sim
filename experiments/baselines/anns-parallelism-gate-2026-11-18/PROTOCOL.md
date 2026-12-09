# Parallelism supply/work inflation gate

Scope: real CPU+NVMe DiskANN search on existing DEEP10M index, then explicitly modeled counterfactual bandwidth/latency sweeps on each newly generated search trace. No hardware/controller modification. No GPU. No source data changes/cache drops. This does not establish HBF physical performance or exhaust PipeANN/FlowANN.

Hypothesis: at fixed quality, conservative search may expose insufficient parallel work; widening may reduce dependency rounds but inflate I/O/work; ordinary cross-query concurrency may already close the gap. The goal is to distinguish these outcomes, not assume a new mechanism.

Native baseline: installed diskannpy0.7.0, PQ compressed vectors, 100000 cached nodes, Linux AIO/O_DIRECT. One shared index with16 preallocated search contexts, concurrency1/2/4/8/16. Cache and maximum search contexts fixed across concurrency. Beam1/2/4/8/16. Tune complexity on queries0..199 for recall>=0.95, then freeze per-beam settings; heldout queries200..999. Queries have appeared in older experiments: holdout is relative to this run's tuning, not virgin data. Record all calibration/failed quality points, not just winners.

Measurements: closed-loop QPS, actual submitted request count/bytes, AIO submit/getevents time, observed outstanding requests, returned IDs and recall. Trace wrapper does not modify requests or search decisions; trace-on/off overhead control required. Observed getevents receipt is not individual device completion. Do not call batch elapsed/n p99 response latency. Serial per-query wave traces identify native round barriers, not intrinsic algorithm dependencies.

Real search widths change the work graph and produce independent traces. Model sweep on each trace: fixed per-query wave/page order, explicit per-query control gaps; hypothetical latency and link bandwidth varied independently, finite I/O slots, optional channel/bank mapping. The model is not calibrated HBF; no arbitrary bank count inferred from bandwidth. Compare instantaneous compute and measured residual control cases. Native fixed-wave replay cannot bound an algorithm that removes those barriers.

Serving followup: real arrival timestamps and response times required for any p99/SLO claim; closed-loop results alone cannot justify admission delay. No SLO is silently invented as a user requirement.

Decision gate: evidence for the hypothesis requires a matched-quality interior width optimum plus residual unmet hardware opportunity that cannot be removed by ordinary concurrency within stated resource/service constraints. If normal concurrency supplies enough work, stop the special mechanism claim. If native barriers remain the explanation, mark strong-async baseline coverage incomplete rather than assert an algorithmic lower bound.

## Executed protocol deltas

- Extended beam sweep with32/64, independently calibrated and regenerated searches; final105 native runs.
- Root nvme1 entered unexplained slow state. Preserved partial runs; main sweep repeated on hash-identical graph copy on nvme0.
- Service experiment uses8 independent index copies, fixed across service comparisons; not memory-matched to shared-index closed-loop sweep. Synthetic Poisson arrivals, actual execution timestamps.
- Replaced finite64-query model batch with warmed repeated empirical mixture (6 permutations,64 warmup,256 measured completions). Initial output preserved.
- Independent io_uring reference rejected initial invalid inflight configuration; preserved error log and corrected before measurement.
- PipeANN/FlowANN not executed. Final conclusions explicitly do not claim strongest-compatible-baseline residual. See RESULTS.md.
