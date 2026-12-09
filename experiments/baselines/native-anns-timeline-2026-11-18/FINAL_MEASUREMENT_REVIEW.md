# Independent final measurement review — 2026-11-18

**Verdict: PASS for a measured end-to-end bottleneck diagnosis of this implementation and machine. NOT PASS for stable capacity, a physical-drive ceiling, an exhausted strongest baseline, or an HBF controller claim.**

The measured service is dominated by raw-record storage-path time and the admission queues it creates. GPU candidate selection and exact reranking do not dominate these runs. Two real, successful open-load runs exhibit prolonged throughput collapse; retaining them changes the conclusion from “approximately 25 QPS capacity” to “normal intervals near 25 QPS, with substantial observed storage-path instability.”

This independent reviewer performed CPU-only artifact checks on `kexin-server`; no GPU rerun or modification to the service/driver was made. Numerical analysis ran remotely. All reported suites had `complete: true` before final certification.

## What was checked

- `audit_complete_runs.py`: complete plan/result counts, unique request IDs, success, monotone per-query phases, bounded IDs and sorted `(distance,id)` outputs, direct BIGANN ground-truth hit recomputation, read-byte accounting, completion-window/QPS arithmetic, per-case worker/cache resource ledger, and same-codec demand/output identity across screen/refine/trace configurations.
- `audit_open_load.py`: independent regeneration of the full Poisson schedule from each declared seed, including the terminating exponential draw and subsequent query permutation; exact arrival/rid/qid correspondence; every recorded backlog sample; all latency and stage statistics; every load-query candidate hash, page hash, output ID and distance against the corresponding quality-run query. All six completed runs passed; no generated arrivals were omitted or censored after the window.
- The same script aligns iostat/GPU logs using each case's monotonic/wall-clock anchor. It discards iostat's since-boot block and retains full one-second intervals within the 60-second window. It saves whole-run ten-second bins, including drain. GPU telemetry is sampled utilization, not a precise compute-duty measurement. iostat is whole-device telemetry, not exclusive process attribution.
- `audit_trace_payload.py`: both traced runs have eight recorded demand payloads and 11,947 extent events. Candidate/page hashes match the actual run; corresponding payloads are identical across trace repetitions; byte/requested-page/extent counts reconcile with query rows; event timestamps are ordered and contained in their query I/O envelopes; workers do not overlap their own jobs.

The actual chain is live MIQ routing, GPU ADC/top-R, physical O_DIRECT reads, native gather, pinned H2D, GPU exact L2/top-10, and returned IDs. CPU routing and control are included. It is a GPU-native search/consume implementation with CPU orchestration, not a GPU-initiated I/O system.

## Quality and compatible baseline evidence

| Configuration | Quality cohort | Recall@10 | Fraction with recall ≥ 0.9 | Closed-loop QPS |
|---|---:|---:|---:|---:|
| 6-byte PQ, R=50,000 | qid 2000–3023, 1,024 queries | 0.959667969 | 0.908203125 | 18.754 |
| 8-byte PQ, R=20,000 | same 1,024 queries | 0.960546875 | 0.909179688 | 24.558 |

Both pass the stated **sample-level** quality thresholds. These query IDs should not be described as demonstrably never previously exposed. This is not a statistical quality guarantee for all queries.

The completed screen and refinement retain identical demands and outputs within a codec while varying active queries, native worker count, coalescing gap/extent, and a bounded cache case. Serial-to-selected-runtime improvement is real: the 8-byte screen moves from 11.730 QPS (`active=1, workers=16, gap=0`) to 24.900 QPS (`active=4, workers=16, gap=8, extent=64`). The quality/load configuration uses this latter runtime, with cache capacity zero. However, the finite screen is **the best tested compatible configuration**, not proof that all compatible optimizations are exhausted. For example, cache was not factorially combined with every gap setting; global in-flight duplicate suppression and broader GPU-stream designs were not fully screened. Any assertion that existing methods cannot resolve the residual must remain open.

The completed refinement outlier `refine8_v1_a4_w16_g8_e64_rep0` remains valid and retained: 2.137 QPS, p99 15,782.114 ms, mean I/O envelope 1,859.558 ms. Its reverse repetition reaches 25.971 QPS. The older refinement iostat lacks per-sample timestamps: its maximum 59.73 ms nvme1 read await is suite-wide corroboration only, not an exact correlation to that query/run.

## Open-load outcomes, including all arrivals and drain

Every arrival is served successfully. QPS counts completions in the declared 60-second arrival window. Latency includes every generated request through final drain; it is not restricted to requests completed within the window.

| Offered rate | Seed suffix | Arrivals | Window completions | Window QPS | Outstanding at 60 s | p99 latency (ms) | Extra drain (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 119 | 593 | 592 | 9.867 | 1 | 322.437 | 0.048 |
| 20 | 119 | 1,213 | 1,210 | 20.167 | 3 | 629.634 | 0.083 |
| 35 | 119 | 2,089 | 1,473 | 24.550 | 616 | 24,384.695 | 24.648 |
| 35 | 120 | 2,131 | 411 | 6.850 | 1,720 | 144,947.556 | 145.507 |
| 20 | 120 | 1,176 | 417 | 6.950 | 759 | 148,534.153 | 143.330 |
| 10 | 120 | 583 | 583 | 9.717 | 0 | 243.565 | 0.000 |

Seeds are `20261119` and `20261120`; rate order is reversed in the second pass. Query order/cohort is reproducible and loops when arrival count exceeds 1,024. Two 60-second samples per rate do not establish infinite-horizon stability or a production p99 guarantee. Even 20 QPS is not consistently sustained in this experiment.

For the first 35-QPS run, the mean per-query I/O envelope is 152.303 ms; producer CUDA-event span is 0.994 ms, H2D 0.540 ms, and exact-consumer CUDA span 0.043 ms. These are overlapping per-query envelopes, not additive system throughput bounds. In the degraded second 35-QPS run, mean admission delay is 106,830.177 ms and mean I/O 375.729 ms; GPU spans remain approximately 1.001/0.542/0.043 ms. The second 20-QPS run has mean I/O 656.576 ms. Admission delay expresses accumulated external queueing, not GPU work.

## Time-aligned evidence for the retained slowdown

The second 35-QPS window starts at **2026-11-18 21:54:01.058550 UTC**. In its first 10 seconds, 236 requests complete. From 20 through 120 seconds, each ten-second bin has only 9–14 completions, while nvme1 reports approximately 36–41 MiB/s, interval-mean read await 25.66–29.61 ms, and queue size around 19–20. GPU sampled utilization is 0–0.2% in those bins. The longest observed per-query native I/O envelope is 9.089 seconds. Around 150 seconds, completion counts return to approximately 241–255 per ten seconds, with nvme1 near 846–961 MiB/s and read await around 0.36–0.38 ms.

This is temporal evidence that the prolonged collapse coincides with the nvme1 storage path's much slower request completion, while GPU demand falls. The whole-window second 20-QPS run independently shows a similar slow state. It is not evidence identifying firmware garbage collection, temperature throttling, NAND sense latency, or an exclusive physical cause.

| Rate / seed suffix | nvme0 read KiB/s mean | nvme1 read KiB/s mean | nvme0 / nvme1 r_await interval means (ms) | nvme0 / nvme1 aqu-sz means | GPU sampled utilization mean |
|---|---:|---:|---:|---:|---:|
| 10 / 119 | 410,340 | 369,435 | 0.855 / 0.480 | 5.909 / 2.942 | 0.983% |
| 20 / 119 | 830,885 | 751,520 | 0.812 / 0.389 | 11.559 / 4.976 | 2.233% |
| 35 / 119 | 1,004,532 | 920,718 | 0.793 / 0.370 | 13.666 / 5.876 | 2.767% |
| 35 / 120 | 268,268 | 235,586 | 0.354 / 21.429 | 3.149 / 16.633 | 0.883% |
| 20 / 120 | 275,223 | 257,879 | 0.406 / 19.737 | 3.428 / 15.449 | 0.617% |
| 10 / 120 | 395,885 | 365,265 | 0.835 / 0.487 | 5.626 / 2.943 | 0.883% |

Each disk average uses 59 fully contained one-second intervals; each GPU mean uses 60 timestamp-filtered samples. The table's r_await is an average of reported interval means; the JSON additionally preserves read-count-weighted means. Those two averages differ substantially during a changing service state and must not be silently interchanged.

## Trace perturbation and interpretation

| Sequence | Trace | QPS | p99 (ms) |
|---:|---|---:|---:|
| 1 | off | 23.130 | 636.664 |
| 2 | on | 25.635 | 513.165 |
| 3 | on | 25.990 | 522.900 |
| 4 | off | 25.756 | 547.073 |

The four runs use the same 64-query sequence, fixed resources, and identical outputs/demand hashes. Trace-on is 10.83% and 0.91% faster than its respective off pairing; this does **not** demonstrate negative instrumentation overhead. It shows no observed large slowdown in these short samples, while first-pass variability prevents a tight overhead bound. Use untraced quality/load data for headline performance and the bounded trace for causal stage structure.

In the first eight queries, mean extent enqueue-to-worker delay is 2.059/2.111 ms, pread-call span 0.462/0.463 ms, and copy span 0.0054/0.0060 ms across the two trace passes. Enqueue time precedes bounded-queue backpressure, so queue delay includes that backpressure. Pread includes the kernel/block/device queues; these events do not isolate media service. Only the first eight queries carry detailed per-extent/demand payloads; they are not a trace of the anomalous load interval. GPU event spans likewise are not a profiler decomposition of pure arithmetic: producer intervals may include host dispatch gaps.

## Claim boundaries and disposition

**Supported:** On this specific native GPU + dual-NVMe ANNS path, raw-record storage-path service and its induced queueing dominate observed latency/throughput behavior. Coalescing, concurrency, and quality-qualified codec selection make material measured differences. Low GPU utilization reflects limited incoming raw-data supply in the observed runs; it does not itself identify the optimal scheduler.

**Not supported:** A 25-QPS stable capacity; a physical NVMe bandwidth/IOPS ceiling; NAND/sense as the isolated limiting mechanism; firmware/thermal cause of the slowdowns; optimality over existing GPU-ANNS designs; superiority of a new controller; or an HBF bank/sense prediction. No HBF bank identity, bank-buffer state, or HBF sense completion is measured here.

The user-requested end-to-end measurement gate has been met. The stronger claim that an irreducible, controller-specific residual exists has not. Design decisions should preserve this distinction rather than using the measured bottleneck as automatic authorization for a controller redesign.

## Reproducible audit artifacts

Local and remote copies of the independent scripts are preserved: `audit_complete_runs.py`, `audit_open_load.py`, and `audit_trace_payload.py`. The remote scripts assert host `kexin-server` and perform no GPU operations.

- `screen6_v1_independent_audit.json`, `screen8_v1_independent_audit.json`
- `refine6_v1_independent_audit.json`, `refine8_v1_independent_audit.json`
- `quality6_v1_independent_audit.json`, `quality8_v1_independent_audit.json`
- `load8_v1_independent_audit.json`, `load8_v1_open_independent_audit.json`
- `trace8_v1_independent_audit.json`, `trace8_v1_payload_independent_audit.json`

`load8_v1_open_independent_audit.json` retains every case's whole-window telemetry and ten-second bins through drain, so the anomalous intervals can be reexamined without relying on this narrative. Earlier source-level checks remain in `MEASUREMENT_REVIEW.md`, `HARNESS_REVIEW.md`, and `PATH_AUDIT.md`.
