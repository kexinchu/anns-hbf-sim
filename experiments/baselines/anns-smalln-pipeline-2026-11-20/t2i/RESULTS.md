# T2I small-query tile, fused selection, and resident scheduling

The paired FP32 experiment improves the strongest measured prior implementation; previous cuBLAS inefficiency is not an intrinsic lower bound. All endpoints include CPU query to CPU complete top10 with GPU coarse routing, metadata/grouping/packing, execution, and drain. This is a resident-index experiment, not HBF or storage measurement.

| Batch | Exact-shape cuBLAS grouped | cuBLAS + multiwarp top10 | Prior dedicated fused | CUTLASS separate | CUTLASS fused |
|---|---:|---:|---:|---:|---:|
| 128 | 27.284 ms | 25.963 ms | 23.159 ms | 16.476 ms | 15.184 ms |
| 1024 | 51.539 ms | 42.264 ms | 79.216 ms | 31.782 ms | 36.035 ms |

Means are from three repetitions over all 2048 confirmation queries, 48 observations per method at B128 and six at B1024. All 61,440 query outputs match the prior reference top10 set; routes match exactly and recall@10 is 0.993798828125. Choices were frozen using validation queries; the confirmation cohort was used historically in previous studies. Results establish improvements within this finite family and workload, not globally optimal kernels.

B128's best fused configuration is query-M32 × candidate-N256, warp16×64, default resource variant. B1024's best separate configuration is M64×N128, warp32×64, default resource variant, selector1024. BM8/16 were included and did not win. K=200 uses exactly 25 BK8 iterations. Useful-pair fractions of threadblock tile capacity are respectively 22.593% and 62.894%; these are geometry quantities, not measured GPU utilization or issued FMA counts. See geometry_summary.json for all frozen configurations.

The fused strategy removes global scores (approximately 297 MB at B128 and 2.378 GB at B1024), but fusion is not uniformly better: at B1024 the separate variant wins. CUDA event envelopes for B1024 separate average GEMM 21.938 ms, local top10 6.906 ms and merge 0.785 ms. The fused box is 31.599 ms plus merge 2.519 ms. These envelopes are not profiler kernel-only sums.

The invalid initial BM8/128-thread kernel is preserved with its failed outputs. The repaired 64-thread version, BM16 and BM32 each pass a full 74,367,638-score validation comparison bit-for-bit against an independent sequential 200-FMA reference. No relaxed-recall workaround was used. Source, dependencies and hashes for formal confirmation are frozen in confirm-source/.

Resident scheduling is now measured. Both partition schemes select two parts using validation, with all host preparation and final result merge charged. Three repetitions again cover all 2048 queries with exact output agreement.

| Batch / chosen kernel | Unpartitioned | Query parts serial | Query parts async | List parts serial | List parts async |
|---|---:|---:|---:|---:|---:|
| 128 / fused | 15.207 ms | 27.310 ms | 27.446 ms | 16.324 ms | 16.089 ms |
| 1024 / separate | 32.110 ms | 46.014 ms | 45.722 ms | 32.743 ms | 32.384 ms |

List partitioning preserves complete query groups within each list; query partitioning reduces shared work and therefore is not an isolated scheduling comparison. Two-stream list partitioning slightly improves on the same-partition serial case but does not beat unpartitioned execution. Same-partition serial/async allocations have the same shapes; different partition policies share the 32 GiB ceiling, not identical buffer shapes.

CUPTI captures establish actual cross-stream kernel overlap of only 0.060448 ms at B128 and 0.382786 ms at B1024 for list-partition async. This alone does not identify SM saturation. Two further host controls remove per-launch attribute changes, then prepare both list partitions before either is dispatched; all preparation remains inside the CPU-to-CPU endpoint. Their B1024 paired means are:

| Host control | Unpartitioned | Two list parts serial | Two list parts async |
|---|---:|---:|---:|
| Original | 32.956 ms | 33.807 ms | 33.118 ms |
| Configure attributes once | 32.536 ms | 33.755 ms | 33.302 ms |
| Configure once + prepare all first | 32.735 ms | 34.090 ms | 33.593 ms |

All 54 control batches match the exact reference. Original and once-configured variants have identical device SASS for every kernel in both libraries. The last two async controls show 0.387682 and 0.372225 ms cross-stream kernel overlap respectively, so these host changes do not reveal a large hidden gain. This remains an implementation/workload finding, not an intrinsic limit on GPU scheduling.

All 20 CUPTI captures pass completeness, record-count, timestamp, dropped-record and error checks. Instrumented spans are reported separately from ordinary timings. Direct queries through each original measured library's own static CUDA runtime confirm all 24 kernel/configuration attribute set/get operations succeed; actual register/shared-memory values are in attributes.json. The initial cross-runtime probe failure is retained as a diagnostic. Hardware DRAM/SM utilization counters are not available.

Artifacts: summary.json, geometry_summary.json, pipeline.json, control_summary.json, attributes.json, activity_analysis.log, raw JSONL activities, per-query NPY answers and routes, frozen source/dependencies, and t2i_actual_timeline.png/.pdf. No further family expansion is required to interpret this finite experiment.
