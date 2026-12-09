# Small-query-axis kernels and asynchronous consumption

Date: 2026-11-20. Status: execution protocol, not results.

Question: does tuning the actual short query axis, together with top-10 fusion and asynchronous scheduling, remove the previously observed cost of default grouped GEMM? No controller modification is presumed.

## Contracts

- BIGANN: frozen 1024 x 20000 uint8 D128 candidates from the original GPU PQ producer, exact squared L2 and ID tie breaking. Rows 0:128 tune; 128:1024 confirm at B1/8/32/128. Original uint64 distance/ID top-10 keys are the reference. FP16 representation or signed INT8 translation is allowed only with exact integer-distance equivalence; all preparation costs count.
- T2I: original 10M D200 FP32 index, IVF4096/nprobe256 and test2048. The existing validation queries tune; test query timing does not choose this round's configurations. This population was used in historical B2048 calibration, so it is a fixed confirmation trace, not a pristine never-observed performance holdout. FP32 SIMT arithmetic, no TF32, original candidate routes, no pruning. Compare every query's top-10 set and recall to the same reference, retaining mismatches and any floating-point tie analysis.
- Each cohort is separate: complete raw-list scanning is not filtered reranking. No additional query-candidate pairs may silently participate in top-10.
- Common device allocation ceiling 32 GiB, including resident data, library scratch, score/partial buffers and pipeline slots. Report actual allocations and pinned-host bytes. A ceiling alone does not establish equal working sets; paired serial/async controls retain the same allocated slot count and capacity.
- Live GPU processes checked before timing; one performance workload at a time across host GPUs. Compilation and correctness preparation may run concurrently before formal timing. Record device UUID, source/build identities and cache state. Prior experiments on another batch size are context, not paired controls.

## Comparisons

1. Retain default-library grouped reference and strongest existing dedicated/fused and cuBLAS selection implementations.
2. Tune a finite true small-query-axis tile family. Record unsupported shapes rather than interpreting failed builds as performance evidence. In T2I's transposed CUTLASS formulation the query axis is **M**, although it is N in the cuBLAS formulation.
3. Compare separate and fused top-10 with complete global merging. Count partial-result amplification, preparation and score writes. Include a same-mainloop fusion control where feasible; faster isolated GEMM alone does not establish an endpoint win.
4. Freeze tuning choices before held-out confirmation; rotate paired method order and retain all repeated outputs, not only the best timing.
5. Compare asynchronous execution to both the same partitioning serialized and the best unpartitioned endpoint. Preserve group reuse when possible. Include enqueue, slot waits and final drain. Verify stream/event ordering and buffer ownership.
6. BIGANN pinned-host streaming includes raw candidate staging, H2D, conversion, distance, top-10 and D2H; distinguish it from resident GPU graph service. T2I resident multistream scheduling is a compute-scheduling test, not an HBF I/O emulator.

## Measurements and interpretation

- Report ordinary complete endpoint wall times separately from device events, graph replay and instrumented CUPTI durations.
- CUPTI kernel and memcpy intervals establish actual overlap and idle intervals. Sum durations, interval unions and intersections are distinct quantities. No sum of overlapping stages is substituted for wall time.
- Report useful/tile-capacity ratios as geometry. These are not achieved hardware utilization or counted executed FMA unless separately supported.
- Low-level custom kernels, preparation, grouping, selection and DMA can trade costs. Assess the winning compatible combination, not independent speedups added together.
- Supply-removal resident experiments and PCIe transfer experiments are not physical HBF measurements. A remaining cost in a finite family is not a universal GPU lower bound or proof of research novelty.
- Stop an implementation branch that is clearly dominated after reasonable matched tuning; preserve negative evidence. Do not stop the whole investigation because one implementation loses.

Primary implementation references: [CUTLASS efficient GEMM](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md), [grouped scheduling](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/grouped_scheduler.md), [CUDA asynchronous transfer requirements](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#asynchronous-and-overlapping-transfers-with-computation).
