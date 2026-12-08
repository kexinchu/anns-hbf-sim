# Independent BIGANN INT8 CPU audit

PASS: both completed suites,8 shapes each, all896 queries×3 repetitions recorded. All16 archived rep0 arrays exactly match original reference, with file hashes verified. All base/kernel/helper/wrapper SHA values match saved source snapshots.

| Suite | B | N | Mean batch ms | Mean per-query us |
|---|---:|---:|---:|---:|
| int8-main-v1 | 1 | 1 | 0.528622 | 528.621510 |
| int8-main-v1 | 1 | 4 | 0.419694 | 419.693586 |
| int8-main-v1 | 8 | 1 | 2.717279 | 339.659915 |
| int8-main-v1 | 8 | 4 | 2.773582 | 346.697721 |
| int8-main-v1 | 32 | 1 | 11.295247 | 352.976483 |
| int8-main-v1 | 32 | 4 | 11.793739 | 368.554349 |
| int8-main-v1 | 128 | 1 | 43.910515 | 343.050898 |
| int8-main-v1 | 128 | 4 | 44.214252 | 345.423843 |
| int8-tracegraph-v1 | 1 | 1 | 0.049724 | 49.723834 |
| int8-tracegraph-v1 | 1 | 4 | 0.052237 | 52.237393 |
| int8-tracegraph-v1 | 8 | 1 | 0.229219 | 28.652393 |
| int8-tracegraph-v1 | 8 | 4 | 0.249475 | 31.184381 |
| int8-tracegraph-v1 | 32 | 1 | 0.815249 | 25.476524 |
| int8-tracegraph-v1 | 32 | 4 | 0.894364 | 27.948881 |
| int8-tracegraph-v1 | 128 | 1 | 3.155864 | 24.655191 |
| int8-tracegraph-v1 | 128 | 4 | 3.451986 | 26.968643 |

## Precision and API shape

uint8→int8 uses the exact shift x−128, q−128; INT32 norms/dot reconstruct the same integer L2. Exhaustive65536 scalar pairs pass independent CPU algebra check; D128 maximum distance8,323,200 and conservative intermediate bound8,388,608 fit INT32. N4 dummy columns are zero in signed space and excluded before key/top10. N1/N4 API pair multipliers1/4 are verified.

## Evidence boundaries

- Each suite independently archives8 rep0 arrays=7168 query outputs. Reps1/2 have completed source assertions and metadata, not archived output arrays. Across both suites16 arrays=14336 independently checked outputs; runtime assertions cover43008 query instances.
- Full896 tracegraph has no extra32MiB touch. Root resident confirmation touches32MiB before each replay. They share query cohort and semantics but not cache perturbation; do not describe as strictly paired or cold-cache comparison. Fixed-first-batch INT8 rows separately include touched and untouched5-replay values.
- Main ordinary wall starts before host pinned copies/H2D and stops after blocking cp.asnumpy returns; it includes conversion, GEMM, keys/top10 and GPU wait, excludes allocation/setup/reference validation. No timing CUDAevents in ordinary path.
- Tracegraph external CUDAevent nodes are inside captured conversion+GEMM+keys+top10 graph. Each real batch is staged and synchronized before graph; D2H and validation occur after service_end. GPU graph scheduling span is not CUPTI kernel-active sum or host wall, and includes no storage/candidate generation/arrival batching.
- Graph wrapper dynamically replaces exact strings in hash-bound base and records wrapper hash; preserved base+wrapper reproducibly specify executed source. No direct expanded-source hash was saved in original result.
- N1 has1x API pairs; N4 has4x API pairs and4x score columns but only column0 is eligible. Candidate signed bytes stay1x. This is API-level arithmetic geometry, not hardware Tensor Core utilization or internal kernel tile occupancy.
- cuBLAS success and integer semantics do not establish Tensor Core execution. Activity/profile evidence is reviewed separately; this audit does not upgrade execution-unit claims.
- Fixed realR20000,D128 candidate consumption only; these results do not cover ANN candidate generation, SSD/HBF supply, group arrival delays or overall endpoint throughput.
