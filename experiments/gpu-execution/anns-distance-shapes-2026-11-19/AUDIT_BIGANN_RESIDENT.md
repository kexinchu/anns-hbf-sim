## Full resident confirmation addendum

Passed: all48 answer arrays and all3 repetitions match original reference rows128:1024. Frozen choices match minimum median of five calibration graph samples on first B queries.

| B | Method | Mean batch GPU ms | Mean per-query GPU us |
|---:|---|---:|---:|
| 1 | batched_f16 | 0.052469 | 52.469332 |
| 1 | batched_f32 | 0.062990 | 62.990094 |
| 1 | grouped_f32 | 0.094598 | 94.597717 |
| 1 | warpdp | 0.032694 | 32.694476 |
| 8 | batched_f16 | 0.222059 | 27.757333 |
| 8 | batched_f32 | 0.332236 | 41.529523 |
| 8 | fuseddp256 | 0.090731 | 11.341333 |
| 8 | grouped_f32 | 0.464094 | 58.011809 |
| 32 | batched_f16 | 0.793344 | 24.792000 |
| 32 | batched_f32 | 1.235322 | 38.603809 |
| 32 | fuseddp256 | 0.244955 | 7.654857 |
| 32 | grouped_f32 | 1.715200 | 53.600000 |
| 128 | batched_f16 | 3.095503 | 24.183619 |
| 128 | batched_f32 | 4.862781 | 37.990476 |
| 128 | fuseddp256 | 0.815153 | 6.368381 |
| 128 | grouped_f32 | 6.741236 | 52.665905 |

- Resident selection uses the first B queries at row0 (B=1/8/32/128), five repeated graph samples per dedicated variant and minimum median. These are within first128; it does not tune on all128 at B<128. All896 confirmation queries are disjoint.
- All48 answer files (43008 query outputs) match original exact keys; each variant/B has 3 complete896-query repetitions. Per-batch timing index maps to row128 + index*B by hash-bound source loop; results rows do not explicitly store per-batch query IDs.
- Graph includes layout/conversion, distance and complete top10 selection. H2D, D2H, host copying, graph construction and fixed-shape metadata are outside. Timed graph event nodes are inside graph; this is GPU service span, not profiler kernel-sum or endpoint wall.
- 32MiB touch precedes every replay on same stream and outside event interval; this is a cache perturbation, not proof of cold hardware cache. No NVMe/HBF supply, candidate generation or batching-arrival latency included.
- Fixed variant order rotates by repeat; measurements are sequential and share GPU clock/thermal history. Strongest measured dedicated choice is restricted to implemented9 variants, not universal optimality.
- Resident benchmark/kernel SHA match saved source; grouped helper is contemporaneous snapshot and not hash-bound in resident result.
