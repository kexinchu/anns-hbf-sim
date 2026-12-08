# Final independent INT8 v2 CPU audit

PASS: all24 archived arrays,8 shapes×3 repetitions×896 queries =21,504 query outputs exactly match original reference. Every output-file SHA, ascending offset coverage, timing length and5 source SHA bindings pass.

| B | N | Mean GPU graph ms/batch | Mean us/query |
|---:|---:|---:|---:|
| 1 | 1 | 0.052092951 | 52.092951415 |
| 1 | 4 | 0.053020190 | 53.020189799 |
| 8 | 1 | 0.219398093 | 27.424761637 |
| 8 | 4 | 0.238948573 | 29.868571620 |
| 32 | 1 | 0.799366102 | 24.980190698 |
| 32 | 4 | 0.876617142 | 27.394285692 |
| 128 | 1 | 3.133147444 | 24.477714407 |
| 128 | 4 | 3.443565664 | 26.902856749 |

Hash-bound v2 wrapper stages each batch and synchronizes, invokes cp.add on8*1024^2 uint32 buffer through scoped() that selects the same st, then launches graph on st. Touch is outside captured start/end events. Graph covers conversion/norm+GEMM+eligible key reconstruction+local/global top10. H2D/D2H and validation outside event interval.

- Cache perturbation policy and held-out cohort now match dedicated/FP16/FP32 resident confirmation; separate execution sessions and method-order/clock history still prevent claims of simultaneous paired sampling or guaranteed identical cold caches.
- 32MiB touch is not hardware-certified eviction. Graph span includes GPU scheduling and is not CUPTI kernel-active sum, host-wall time, or whole ANNS throughput.
- All24 answers now archived, so v1 repeat-archive limitation is resolved for v2. v1 retained as distinct evidence with different cache policy.
- Input/compute enums and source arithmetic preserve lossless signed shift and INT32 exact distances. API multiplier N4=4 describes dummy-column work, not internal tile utilization. No GPU was initialized by this audit.
