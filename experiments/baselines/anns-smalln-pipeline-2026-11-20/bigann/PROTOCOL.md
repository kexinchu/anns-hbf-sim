# Frozen BIGANN small-query tiles and transfer pipeline

The dataset is the same old 1024×20000×128 uint8 candidate trace with original IDs, queries, and uint64 distance+ID top10 reference. Rows 0..127 calibrate this experiment; 128..1023 confirm every configuration selected before confirmation. These queries have appeared in earlier experiments: this is a within-cohort configuration split, not a pristine scientific holdout. No new NVMe producer or HBF hardware is measured.

## Actual finite implementations

Four dedicated candidates are included: warp_dp + select256 + merge1024, and fuseddp64/128/256 + complete recursive top10 merge. The previous B1 strong warp_dp path is retained.

Six real CUTLASS specializations compile independent block/warp kernels. Physical operands are Q[Mpad,128] row-major and X[128,20000] column-major. Query axis is CUTLASS M, candidate axis N, transposed relative to the earlier cuBLAS M=20000,N=1 call. Only query row0 is real/eligible. API Mpad values 1/2/4/8/16 are tested where no larger than the actual query tile; dummy rows contain zeros and never enter top10.

| cfg | arithmetic | query tile | candidate tile | warp query/candidate | K tile | threads |
|---:|---|---:|---:|---|---:|---:|
| 0 | FP16 input, FP32 accumulation | 16 | 64 | 16/32 | 64 | 64 |
| 1 | FP16 input, FP32 accumulation | 16 | 128 | 16/32 | 64 | 128 |
| 2 | FP16 input, FP32 accumulation | 16 | 256 | 16/64 | 64 | 128 |
| 3 | FP32 SIMT | 4 | 128 | 4/128 | 8 | 32 |
| 4 | FP32 SIMT | 8 | 128 | 8/64 | 8 | 64 |
| 5 | FP32 SIMT | 16 | 128 | 8/64 | 8 | 128 |

Mpad1 is not a one-row TensorOp hardware tile. A genuinely single-query dedicated SIMT/DP4A path is retained separately. Two output modes share each CUTLASS mainloop: materialize eligible uint64 keys then independent select256, or fuse exact local key top10 in the same CTA with CUB radix sort. Both include final global top10 merge. Actual u8→float/half conversion and norms are included in resident and streaming compute. FP16 represents every u8 value exactly; every D128 dot/norm/L2 intermediate is exactly representable in FP32. Original ID ties are retained.

All 58 finite candidate combinations were correctness-tested on q0 and q129, including every candidate key for the materialized path and original top10 for fusion. Pipeline smoke exercises ring wraparound for dedicated, matrix-fused and matrix-materialized variants, both ordinary launch and graph submission modes. Real traces include candidate tail tiles. Frozen main tunes every candidate on all first128 queries, three repetitions, then freezes independent dedicated/materialized/fused winners per B1/8/32/128. A same-mainloop-unfused control uses the fused winner's tile and Mpad; it does not replace the independently best materialized path.

## Timing and resource contract

Resident confirmation uses graph-internal external event nodes and replays all 896 queries for three repetitions. Signed/float conversion if needed, norms, actual kernel, eligible keys and full top10 are inside the graph. A same-stream 32 MiB add occurs before each graph, outside timed nodes, matching earlier resident tests. This is a cache perturbation, not certified eviction. The span includes GPU scheduling, not merely summed kernel activity. H2D/D2H and graph construction are outside this resident scope.

Primary host-payload stream uses no artificial cache flush/touch: newly supplied real payloads determine cache state. Both serial and async have the identical three allocated slots, identical maximum scratch arrays and pinned bytes, and the same plain (untimed) per-slot CUDA Graph execution of each frozen compute method. No variant receives a smaller buffer budget because it does not use the converted scratch. FP16 uses a prefix alias of each slot's FP32 scratch and is never concurrently used by another method. Each slot separately owns raw input, query, IDs, conversion storage, norms, keys, partials, final output, pinned input/output and events. Immutable code is shared; there are no mutable BLAS handles.

All H2D submissions use one copy stream; compute uses one stream; D2H uses another. Dependencies are H2D-ready → compute wait → compute-complete → D2H wait → returned-event. A slot is not overwritten until its returned event completes and its answer is copied to the final CPU array. The serial control drains each submission immediately; async drains at slot reuse and final completion. Both allocate all three slots. Ordinary makespan starts before the first host staging copy and ends after every answer is CPU-available and copied, including fill, waits and final drain. Exactly-once query coverage is saved with slot IDs and query offsets. Every repetition's answer array is retained.

The common device ceiling is 32 GiB. Ledgers record all explicit arrays, sampled total device usage, pinned payload and graph setup separately. This does not certify an unobserved instantaneous device-memory peak. Host-memory budget is separately stated. At B128, a supplementary pinned-ready control pre-pins/copies the entire 896-query payload outside its timer. Both serial and async retain that identical extra pinned allocation and unchanged three slots; initial pin/copy cost and bytes are reported. This control isolates host staging and never substitutes for the primary endpoint.

Ordinary performance runs have no per-stage timing events beyond necessary dependency events. Dedicated CUPTI runs separately capture actual kernel/copy intervals plus host staging markers; they use the new round's activity library. Actual overlap and throughput improvement must be reported separately. Endpoint markers are inside the stream function, after graph setup and before first staging through final drain. Pre-existing graphs do not cause extra warm H2D copies inside this interval.

## Retained invalid attempts

- FP16 K32 with too many loading threads produced a zero-size fragment at compile time; K64 actual tiles are used, with failed source/build logs retained.
- Original small SIMT tiles with BK8 and excessive thread counts compiled but produced wrong scores. Independent header review found A shared-store address aliasing when the thread map expanded beyond the small tile. Changing only accumulator scatter did not fix it, as expected. A proposed BK32 fix failed padding divisibility assertions. Reducing warp count while retaining BK8 produced the verified configurations listed above. No failed configuration contributes performance points.
- Initial formal main-v1 stopped at its first answer save because a filename argument collided with metadata label. It is retained; main-v2 uses only the corrected output-argument name. Kernel/stream/timing behavior was unchanged.


## Completed profile controls

`profile.py` captures all896 queries (seven B128 chunks), not the older bench profile branch's single128-query batch. Four original raw-supply serial/async profiles are preserved. `profile_warm.py` adds a complete same-range ordinary warm pass before capturing those same896 queries, records that warm pass separately, and preserves all old profiles. `profile_ready.py` uses the explicitly budgeted pre-pinned payload with preparation outside capture. There are ten completed diagnostic answer sets in total; all match the original reference. Formal timing source stayed unchanged across these independent wrappers.
