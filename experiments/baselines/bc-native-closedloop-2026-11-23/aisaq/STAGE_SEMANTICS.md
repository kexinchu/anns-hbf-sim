# Native stage and resource semantics

`results_L_stages.csv` is produced only with `BC_TRACE_STAGES=1` in the instrumented driver. `query_row` maps to the unchanged common split order; join it to the root's `*_qids.npy` for original query ID. `steady_ns` uses `std::chrono::steady_clock`, and `sequence` is local to each query. No global merge or future dependency is inferred.

| Kind | Event | requests/bytes meaning |
|---:|---|---|
| 0 | query function about to execute | zero; not arrival time before worker admission |
| 1 | graph/reorder blocking read begins | actual `AlignedRead` request count and sum of `len` |
| 2 | that blocking read returns | same batch count and bytes, not per-device-completion timestamps |
| 3 | PQ read submission routine begins | number of requested PQ vectors; **not** physical request count; bytes unknown/zero |
| 4 | PQ submission routine returns | actual coalesced noncached request count and sum of 512B-sector lengths |
| 5 | all PQ results for that invocation consumed | same submitted request count and bytes |
| 6 | query function has returned | zero; result in caller-owned output arrays |

Graph stage 1→2 includes the native blocking reader's software and kernel path. PQ 3→4 includes cache/coalescing and submission; 4→5 includes waits and incremental PQ distance work. These intervals are not pure device service time. Software-cache-hit-only PQ calls may have kind 4/5 with zero requests and bytes; they are excluded from `pq_stages` because no I/O batch was issued.

`graph_stages` counts nonempty blocking graph/reorder batches. `pq_stages` counts PQ calls issuing nonzero I/O. `iterations` counts native retset expansion-loop iterations, including iterations served from already available data. These are different quantities. None is an algorithm-independent measure of critical-path DAG depth. In particular, native AiSAQ `n_hops` omits PQ stages; it must not be compared directly with a zero/incomplete PipeANN `n_hops` field.

`graph_bytes` comes from actual requested lengths. `pq_bytes` comes from submitted native read sector lengths, not `n_4k`: the official counter increments `n_4k` for PQ requests even when the read is based on 512B sectors. Quantities describe host requests, not NAND senses, physical internal bytes or deduplicated unique bytes. The smoke audit reconciles every event with per-query counts, stage pairs and bytes, and validates unchanged result IDs/distances.

Main `timing` runs use the control driver, which retains only native existing stats plus the common two-clock wrapper timer. `instrumented` runs have additive counters and optional timeline collection. Both implement identical explicit cache warmup and wrapper export. Output file writing and recall auditing are outside the timed native batch. Wrapper p99 excludes time waiting for OpenMP worker assignment. Root's process monitor separately reports launch-to-exit time, RSS/PSS/process I/O and device-wide counters. RSS budgets are measured, not enforced; device-wide counters include unrelated users and do not replace request-level counters.
