# Independent audit protocol: real small-query tiles, top-k and pipeline

Status: protocol and source audit only; no new GPU measurement by this reviewer. Old evidence is unchanged. This screen tests stronger implementations on frozen real workloads before interpreting a residual as intrinsic or proposing controller changes.

## 1. Frozen contracts and scope

Maintain two distinct workloads:

- BIGANN: exported public uint8[1024,20000,128], original IDs and queries, exact integer squared-L2 and original `(distance<<32)|ID` reference. Rows0:128 are available for this round's kernel tuning; rows128:1024 are confirmation. Those queries were used historically, so this is a new per-experiment configuration split, not a pristine scientific holdout. Do not substitute trace positions for original IDs.
- T2I: existing FP32 D200 complete-list scan, identical IVF4096 index/list membership, nprobe256 and unchanged coarse routing/recall contract. Preserve the original reference route and result for every query. Historical2048 queries were all used for CUTLASS timing calibration: a new within-cohort split must be identified as such, or use genuinely distinct calibration/confirmation queries. Do not claim untouched holdout for old2048. Different batch sizes alter each list's query-count distribution; calibrate on the intended B without consulting confirmation times.

Declare distance/similarity, operand layout, exact shapes, precision, candidate membership, tie handling and returned object before timing. T2I FP32 implementations may use different FMA accumulation orders: equality of final top10 sets/declared tie contract and unchanged recall must be checked, not silently replaced by an arbitrary looser recall tolerance. Save score/error diagnostics separately if diagnosing a mismatch. BIGANN requires exact original keys. No TF32/3xTF32 or lossy compression in a same-FP32-SIMT claim; any alternative arithmetic is a separate arm with its own correctness evidence.

Do not conflate these timing scopes:

1. Resident candidate/list consumption with prebuilt metadata: includes declared layout conversion, kernel and full local/global top10; excludes producer/grouping only if explicitly stated.
2. Resident-index query endpoint: host query through routing, grouping, allocation/preparation, scan and returned global IDs.
3. Host-payload candidate endpoint: includes host staging, H2D, consumption and returned top10; no NVMe producer unless actually replayed.
4. Stream of endpoints: first measured submission through final drained answer, includes all copies and admission waits within that finite stream; not arrival-SLO measurement unless real arrivals are generated.

No scope above measures HBF, sensing/bank behavior, whole-system ANN capacity, or a hardware roofline by itself.

## 2. Required compatible baseline composition

T2I must retain the strongest measured compatible components: tuned exact-shape CUTLASS materialized scores, independent1024-column/four-query-warp selection, and strong interleaved cuBLAS bucket baseline. Do not revert to old128-column selector or split-phase cuBLAS and call that the strongest baseline. Keep default/resource-tuned CUTLASS variants when feasible; old tuned fusion crossed an occupancy threshold. A no-fusion same-mainloop arm is needed to attribute fusion, while the independently best materialized arm is needed for the final performance comparison. Fusion may change partial-top10 count and merge cost; both belong in its complete service/endpoint.

BIGANN must retain the frozen strongest dedicated candidates from the earlier measured family plus relevant matched FP16/INT8 or small-query CUTLASS controls. A library's default shape is only one implementation. Dummy N padding is an explicit API-work/resource tradeoff, not a hardware minimum. Real union/grouping work is included in the applicable endpoint; do not add nonmember candidates to top10.

For the final pipeline comparison use each arm's compatible optimized kernel/selection, matched precision, output and allocated buffer slots. Also retain an equal-buffer serialized control of the same frozen implementation to isolate scheduling. A sequential one-buffer baseline versus an asynchronous two-buffer path does not alone identify scheduling benefit.

## 3. Existing CUTLASS source findings and must-fix hazards

Inspected `hbf-cutlass-2026-11-19/{cutlass_stream_topk.cu,cutlass_select_topk.cu,cutlass_occupancy.cu,bench.py,bench_final.py,cublas_multiwarp.py,occupancy_control.py,FINDINGS.md}`.

- **Actual query axis is M in this T2I kernel.** A is grouped queries `[M,200]` row-major; B is list candidates `[200,N]` column-major over row-major stored vectors. BM/WM shrink the query tile. By contrast the old BIGANN cuBLAS call is M=R,N=1. Report query/candidate axes as well as literal M/N so transposition does not reverse the intended intervention.
- Existing template family supports configurable BM/BN/WM/WN via CUTLASS SIMT `DefaultGemm`, with actual admissibility subject to instantiation/compiler checks. Old minimum BM32 is not proof BM8/16 is impossible. Failure of one configuration does not justify substituting a different tile under its label. Save invalid configurations/build logs.
- **BM8 is unsafe with unchanged fixed16-row epilogue.** Fragment scatter writes only BM rows, but fused selector loops over16 rows and materialized output copies16×BN entries. Bounds against global query count alone may consume unwritten shared rows or overlap the next tile. Bound all epilogue reads/stores by `stripe+r < BM` or a common valid stripe-height. Preserve barriers; do not place CTA synchronization behind per-thread boundary checks.
- Accumulator coordinates depend on actual CUTLASS `IteratorC::Policy`, lane layout, warp arrangement and iterations. Retain/check this mapping for every WM/WN; do not copy a hardcoded old mapping. Check complete score matrices or deterministic all-position synthetic coverage for edge shapes, not only top10, before timing. Shapes around M1/7/8/9/15/16/17/31/32/33/63/64/65 and nonmultiple N tails are useful for real boundary coverage, subject to compiled shape support.
- Selector `select_row` currently ties by candidate position within a list/tile. Verify this is compatible with the retained reference/tie policy and final merge; equal scores across boundaries must not silently discard required original IDs. Test finite equal-score cases and less-than10 valid entries; mask dummy/tail entries without allowing duplicate sentinels into valid top10.
- Fused partial offsets use GEMM BN; separate selection uses independent selector span (currently1024). Recompute `tiles`, `pd`, `qo`, tasks and merge extent consistently per mode. Do not reuse materialized offsets for fusion or silently truncate partials.
- Old driver hardcodes B2048 and global q/gt. Every new calibration/batch/slot must use matching B, list counts, qg/qp/sp/tasks/pairs, output and reference range. Old `pairs/256` encoding depends on unchanged nprobe256.
- Launch-bound/resource changes depend on Threads=(BM/WM)*(BN/WN)*32. Record actual compiler registers/spills/shared storage and requested carveout; the old128-register/two-CTA observation does not automatically apply to new small tiles. Check return statuses from attribute changes and launches.
- Legacy drivers use nested dynamic source rewriting and global FAISS/CuPy state. Preserve all base and wrapper hashes and, preferably, expanded executed source. Avoid unproven cross-stream reuse of coarse-resource state, scratch, handles or mutable globals.

These source findings were sent directly to the implementing agents before GPU timing.

## 4. Tuning and confirmation

Record candidate configuration set, supported/failed configurations, warmup/JIT, exact tuning rows/shapes, metric and selection rule. Freeze one winner per intended regime using calibration only. Explicitly separate best-of-calibration selection from a retrospective best-of-confirmation summary. Run confirmation on identical queries for all arms, with rotated or balanced order and repeated complete passes (at least3 where already planned); retain every raw sample and output. Reuse a fixed shape plan only where the deployment and comparison legally provide it, and report construction outside or inside scope consistently.

For causal tile comparisons hold arithmetic, output, schedule and selection policy fixed, apart from the changed tile. Report task counts, useful pairs, API padded pairs, full-tile geometric work and partial-result sizes separately. Do not equate padding ratios with issued FMA counts or measured utilization. For fusion controls include all local/final selection and any layout conversion, then compare against independently tuned materialization; do not sum savings from overlapping counterfactuals.

## 5. Async correctness, resources and timing

Before accepting pipeline results, audit the slot state machine:

`FREE → host payload ready → H2D submitted/completed → compute dependencies satisfied → output D2H completed → CPU answer available → FREE`.

Every slot owns or safely leases pinned payload, device input, grouping/shape metadata, scratch/partial scores, output, events and stream-sensitive library state. Keep Python/C++ allocation references live until dependent GPU operations finish. Do not overwrite pinned memory before H2D finishes, device memory before readers finish, or output before D2H completes. A shared immutable index may be shared; mutable FAISS resources/cuBLAS handles require explicit stream binding/serialization or per-slot ownership. CuPy current-stream context alone does not establish a FAISS stream dependency. Errors must invalidate the run and still drain/clean safely.

Use equal **allocated** slots, pinned bytes and GPU budget in serial/pipeline controls. Match common32GiB total device budget including shared index, all simultaneously live slots and scratch; CuPy pool cap alone does not cover library allocations. Record sampled device usage and any unobserved transient-peak limit honestly. Count host buffers and retained result arrays separately. Do not compare a32GiB per-stream allowance with a32GiB total baseline.

Finite-stream throughput uses wall time from before the first measured host submission/copy to after the last result is CPU-available, with full warmup drain beforehand and full final drain. Include fill/drain costs in primary numbers. Avoid reporting only interior steady-state samples or last-issued timestamps. Preserve batch IDs, input ranges, enqueue/admit/copy/compute/return timestamps, completion order, answer hashes and total submitted/completed counts. Exactly-once coverage must hold even if completions reorder. Distinguish host issue time from device completion; cross-stream stage times may overlap and cannot be added as a serial breakdown.

Ordinary performance runs should avoid forced per-stage synchronization. Separate diagnostic event/timeline runs may locate dependencies. All device event times must share a valid common origin or be transformed with a documented calibration; events on unrelated streams cannot be assumed directly comparable without an ordering/reference strategy. Evidence of overlap must be actual overlapping device intervals/timeline, not merely two streams or async API usage. Report temporal overlap and net makespan improvement separately; independent operations can contend and reduce throughput.

Do not hide a producer: routing/grouping/query copy must remain inside a claimed T2I endpoint. Precomputed routes are permitted as an explicitly named consumption-stage control only. A full8GB index refresh is a transfer stress control, not optimal demand supply or HBF. BIGANN payload pipeline does not include real NVMe service unless actually executed.

## 6. Independent acceptance and reporting

The independent CPU audit will verify:

- source/header/library/build hashes and exact completed configuration manifest; base and wrapper sources for generated code;
- all expected B/config/repetition/query ranges, with no gap/duplicate/truncation; complete finite-stream drain;
- every archived output for every repetition against unchanged original reference; routes/candidate membership and T2I recall/set contract, BIGANN exact keys;
- raw sample counts, finite positive times, means/quantiles/throughput from matched denominator and complete wall span; diagnostics not pooled with normal timings;
- tile/padding/partial-byte ledgers, per-slot/total resource bounds, and stage/overlap scope;
- excluded builds/runs and failure reasons retained; no unsupported configuration silently omitted from a denominator;
- best measured compatible implementation rather than universal optimality, and engineering gains separated from unsolved residual/novelty claims.

Save all-repetition answers and offsets. Runtime assertions are valuable but do not replace independently auditable archived arrays; if a legacy arm only archives one repetition, label that evidence boundary. No closure claim until the final source and completed results have been read back. No new experiments are launched by this reviewer; any discovered blocker is returned to the assigned implementation agent/root.
