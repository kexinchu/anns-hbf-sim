# BIGANN INT8 compatible baseline: completed

INT8→INT32 cuBLAS is supported and preserves the original exact BIGANN L2/top10 semantics for every tested query. N=1 and N=4 both work. Padding to four query columns did not improve the matched resident graph mean in this experiment. This is a verified ordinary cuBLAS INT8 baseline, not proof of Tensor Core execution or global optimality.

## Primary matched results

The ordinary host run and the resident graph run are separate experiments. Each configuration uses the same frozen real 20,000×128 candidate records and original IDs per query. Queries 0..127 warm the path; queries 128..1023 are confirmed for three repetitions. Host times include pinned-buffer copying, H2D, signed conversion/norms, GEMM, keys/top10, and D2H, without timing-event instrumentation. Resident graph spans include signed conversion/norms, GEMM, keys/top10, and device scheduling; transfers and fixed metadata setup remain outside timed nodes.

| Batch | API columns | Ordinary host batch mean (ms) | Matched resident graph batch mean (ms) |
|---:|---:|---:|---:|
| 1 | 1 | 0.528622 | 0.052093 |
| 1 | 4 | 0.419694 | 0.053020 |
| 8 | 1 | 2.717279 | 0.219398 |
| 8 | 4 | 2.773582 | 0.238949 |
| 32 | 1 | 11.295247 | 0.799366 |
| 32 | 4 | 11.793739 | 0.876617 |
| 128 | 1 | 43.910515 | 3.133147 |
| 128 | 4 | 44.214252 | 3.443566 |

Primary resident numbers come from `int8-tracegraph-v2`: each replay is preceded by a 32 MiB device add on the same stream, outside timed event nodes, matching the root resident protocol. This is a reproducible cache perturbation, not a guarantee of hardware cache eviction. `int8-tracegraph-v1` remains a no-extra-touch control and must not replace v2 in the matched primary table. Changes between separate runs cannot by themselves establish a causal cache effect. Configurations run sequentially rather than interleaved; ordinary wall differences between N1/N4 also include run-state variation.

Every one of the 24 v2 answer arrays contains all 896 queries in ascending order and matches the old reference bit-for-bit. JSON records include each repeat, batch offsets, query count, and output hash. The independent CPU audit checks all 21,504 query executions, source hashes and complete coverage. Ordinary host and v1 graph also asserted all three repetitions against old reference during execution, but saved only rep0 answer arrays; that evidence limit remains explicit.

## Actual GPU implementation observed

Separate warmed B128 CUPTI diagnostics captured five kernel records each, with zero drops, timestamp errors or collector errors:

1. `convert_i8` performs lossless signed conversion and norm calculation.
2. cuBLAS chose `gemmSN_kernel_int32<...,true,1,...>` for N1 and the corresponding `...,true,4,...` specialization for N4; the names contain `cublasGemvTensorStridedBatched` argument types.
3. `make_keys_i8` consumes only eligible column 0.
4. Existing `select256` selects local top10.
5. Existing `merge1024` returns final exact top10.

The word `Tensor` in an argument type is not an instruction counter. No Tensor Core utilization or IMMA instruction count is established by these activity records. N1 diagnostic conversion/GEMM/local-selection durations were 1.468327/1.390823/0.435234 ms; N4 were 1.403392/1.745056/0.435104 ms. These include profiling overhead and describe a single warmed resident batch; they do not replace ordinary or all-trace graph measurements. Raw names, timestamps, geometry and interval unions are retained.

## Exactness, resources and retained failure

`x-128` and `q-128` are lossless signed-int8 transformations. Norm+normq−2dot remains exact in INT32, including worst-case D128 bounds. N4 performs four times the API dot pairs and materializes four output columns; three shifted query columns are zero and only original column 0 is eligible. The signed candidate payload remains one byte per dimension, equal to the raw candidate payload size; original and converted buffers both remain allocated and are separately charged. Per-configuration explicit device arrays, pinned payloads, score sizes, fixed metadata, allocation time and the 32 GiB CuPy-pool cap are in result ledgers. Pool cap is not a claim that every external allocation is measured.

The first independent CUPTI wrapper failed before `Activity.start` because its exec namespace omitted the Activity symbol. The failed log/result remain as `int8-profile-b128-n1`; the fixed wrapper used the new `n1-v2` paths. This did not change or invalidate the completed host/graph source or measurements.

Sources remain frozen: `bigann_int8.py` SHA256 `0d2e4259d5034295c79a24225ef691df84c5621fd2b106bd3caa2f15b26131d4`; kernel extension SHA256 `c0a632f1d1ce769100e40db4ec850162f632c84b09108270563705f1cdc8d6a9`. The prior main/kernel/wrapper files were not modified by these experiments.

Local evidence: `INT8_FINAL_AUDIT.json`, `int8-evidence/int8-main-v1/`, `int8-evidence/int8-tracegraph-v2/`, both raw activity JSONLs and summaries. Full remote paths share `/dev/shm/kec23008-anns-distance-shapes-20261119/`. GPU work has ended and compute-app inventory was empty when the window was released.

Remaining implementation boundary: no claim that default cuBLAS skinny INT8 dispatch is the strongest possible INT8 path. Packed IMMA/CUTLASS, alternate orientations and algorithm selection remain untested. This completed compatible control closes the missing ordinary INT8 comparison without inventing Tensor Core evidence.
