# Three scoring paths: protocol and evidence boundaries

- Authorized host: cloudsys02; GPU0 UUID GPU-513bd779-a9a3-bcfc-e831-b41f91b87b80, RTX A6000. GPU1 is not used.
- Independent directory /dev/shm/single-query-scorepaths-kec-20261207; original experiment remains unchanged.
- Each launch group checks other GPU0 compute processes. CPU work runs nice 19 / idle I/O priority, one BLAS thread. No clocks, driver permissions, or other processes are changed.
- Same graph, layouts, raw 4 KiB three-node FP32-vector pages, full 10M backend, 64 MiB active page cache, 32 page credits, 9 CTAs of 256 threads and candidate capacity <=256.
- Same original frozen search L per mode/query, no query-specific retuning this turn. Only eight independent held-out queries are available in the original fixture set. Recall equality on these eight is not population-level noninferiority.
- ffma: half2 vectorized loads, FP16 operands converted to FP32, two FP32 FMA chains per lane, FP32 warp reduction.
- mma: direct global-cache to register fragments, m16n8k16 FP16 inputs / FP32 accumulator, query stored once (208 half elements), no shared A/B/C matrix, direct extraction of first column. Eight duplicate arithmetic columns still exist; no claim of perfect GEMV utilization.
- half2: native __hfma2 with 3–4 FMA steps per lane/component, followed by FP32 warp reduction. CPU emulation rounds each step to half; not equivalent arithmetic to FP32 accumulation.
- All paths share the same resident kernel and its compiled resource allocation, page conversion, admission rules and sorting.
- First compile used 128 registers with fully unrolled MMA. Rejected before GPU testing. Final compile uses a non-unrolled MMA loop and maxrregcount=92. Actual allocation is recorded in compile.log, no spill loads/stores.
- Numerical probes share score_rows with resident code. Test includes zeros, cancellation, positive large values, partial tiles, random enabled masks, and noncontiguous cache slot order. CPU numerical reference plus independent CPU reconstruction of every real search round verifies parents, demanded pages, fresh pages, admitted candidates, sorted queue, score count and completion ordering.
- Gate-only full-backend run precedes performance measurement. Approval requires all 96 mode/query/path gates to pass and the same per-query recall across all modes and paths.
- Performance is single-query CUDA Graph execution, nine repeats per configuration after warm-up, state reset included in external CUDA event timing. GPU-resident timestamps report search-only and per-round publication/worker-completion/merge. Path order rotates across query/mode. CPU response is timed separately and excludes later result downloads.
- Logical GPU request publication is measured by device globaltimer at EPOCH publication; first-page timestamps are allocation/start markers, not hardware memory-transaction issue timestamps. No physical HBF exists in this experiment.
- Nsight Systems records actual CUDA GPU timelines. Nsight Compute collects source/SASS counters in separate replayed runs; replay runtimes are never substituted for normal query latency. Profile configuration order is ffma, mma, half2, representative B/query0.
- Scores, CPU reference scores, per-round traces and page timestamps are preserved in compressed NPZ. All reports/configs/logs and input hashes are retained. Profiler sample fractions are not module wall-time fractions.

## Precision contract amendment, before any performance run

The original fixed L and a common L=256 sensitivity both yielded 97.5% recall for ffma/mma and 98.75% for half2 on the eight-query set. These correctness-only runs are retained and have no timing claims. L=256 does not resolve this precision-induced ranking difference.

The final_common version uses the three scoring paths for navigation, then rescoring of every final retained candidate from the already-loaded FP16 cache with the same FP32 FMA/reduction, followed by a common 256-key sort. This is charged to all three paths, inside the resident kernel and query timing. It adds no raw-page reads or cache capacity. It is an explicit endpoint-precision extension, not a claim that the bare half2 and FP32-accumulator paths have equal quality. It cannot recover candidates lost during navigation. The original fixed L values are restored; all query quality gates must pass again. This is exploratory evidence on eight previously examined queries, not a newly held-out population quality guarantee.

The compiled final_common kernel has 91 registers/thread, 44,256 bytes shared memory/CTA and zero spill loads/stores, within the old kernel's 92 registers/thread and 49,504 bytes shared memory envelope. Three branches share one binary and identical resource allocation.

## Final v3 audit correction

final_common retains the superseded implementation and its timing/profile. The reviewer found that an all-scored task tile could still execute zero-input MMA. final_v3 applies the same uniform any_score guard to all three paths and reruns the full correctness / timing / profiling sequence. No resources or precision semantics change. Source profiling covers A-cache/query0 and B/query0 in order, each ffma, mma, half2. Performance tables must use final_v3 only.
