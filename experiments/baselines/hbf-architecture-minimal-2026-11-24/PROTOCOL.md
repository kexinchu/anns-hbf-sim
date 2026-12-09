# Three architecture discriminators — execution contract

Frozen before new measurements on 2026-11-24. This is an experiment contract, not a result.

## Common workload and accounting

- Corpus: existing LAION10M `base.10M.fbin`, N=10,004,480, D=512, FP32, **raw squared L2**. Do not reuse cosine ground truth.
- Queries: existing `query.10k.fbin`; tune [0,512), evaluation [512,4608). Existing exact-L2 top-10 ground truth must be independently spot-checked against corpus/query contents. Small smoke runs do not qualify as final evaluation.
- Quality: recall@10 >= 0.96 on held-out evaluation; tune configurations on the tuning split, freeze before reading evaluation results. Report quality and uncertainty, not only pass/fail. Match a common floor; do not falsely call unequal recall exactly equal.
- Device algorithm allocation ceiling: 8 GiB, including resident codes, graph/routing, IDs/descriptors, query state, selection/LUT workspace, staging and cache. Report CUDA/library context separately and physical peak. This is an imposed capacity ceiling on a 48 GiB RTX A6000, not physical out-of-core on an 8 GiB device.
- Pinned host staging ceiling: 1 GiB. Read-only corpus/index backing in host memory is separately recorded; it is not a free GPU cache. No replicated raw corpus on disk.
- Primary arrival contract: at most 128 ready queries; the next 128-query window is released after the current window completes. Within a window, coalescing, multiple contexts and asynchronous supply/compute are allowed. No future-window page sharing. All 4096 queries available at once is a separate bulk-throughput experiment; its results are not compared as if they had the same latency/arrival semantics. CPU compute/supply workers: at most eight; driver helper threads separately identified.
- Unused capacity may be assigned to a legal page cache or workspace; report whether each arm actually implements that capability. Equal ceilings do not require equal used bytes.
- Author/native compressed implementations, resident no-rerank configurations, native graph search, page coalescing/full drain and bounded asynchronous execution are deployment controls. Missing compatible baselines block global superiority claims.
- Cold and warm-cache observations must be separate. No evaluation-query-trained cache. Shared pages are reusable only after an actual legal request supplies them.

## Interventions

**A — representation precision.** Compare two resident code precisions, independently tuned candidate/refinement settings at the common quality floor. Retain no-raw-rerank native compressed configurations. GPU execution is measured; hypothetical outer-link bandwidth is changed independently of cold-page supply and response rules.

**B — graph edges and feedback.** Reuse the native GPU graph engine and original R64 graph as a strong control. If constructing two R32 subgraphs, select both from the same canonical R64 edge universe, fix each node's target degree, entry navigation, block partition, representation, local stopping and runtime. Count repairs within the degree budget. Block locality is based on a fixed data-derived partition, not arbitrary IDs. A block can span multiple 4 KiB pages. A completion-visibility-delay intervention holds request/buffer credits until actual release; it is an experimental endpoint, not a physical NAND timing claim.

**C — materialization boundary.** Fix partition, coarse representation, fine representation, decoder and final precision. Compare coarse filtering followed by page-coalesced fine fetch with fetching the complete routed block before the same GPU filtering/refinement. Full fetch does not require full scoring. Initial raw-FP32 fine-data comparison may keep identical resident coarse codes in both arms; it cannot claim freed-residency benefits. Use actual row-major byte addresses, not a free list-contiguous layout. Native resident IVF-RaBitQ can invalidate the need for either raw-data path at this budget/quality.

## Measurement and evidence boundaries

1. **Real measurements:** GPU events, wall time, actual host-memory/PCIe transfers, outputs, page requests, bounded buffering, allocation ledger, device occupancy/conflicts. RTX A6000 uses GDDR6; do not label its timings HBM measurements.
2. **Causal host endpoint interventions:** executed delay/bandwidth gates with real search feedback. Report host overhead and the actual injected condition. They do not predict HBF throughput.
3. **Conditional costs/bounds:** explicit, uncalibrated assumptions on outer service. Separate bytes/link demand, page-supply demand, GPU work, dependency latency and queueing. No multiplication of observed PCIe time by a bandwidth ratio. Static trace replay is not a new algorithm in the loop.
4. The existing `anns-hbf-sim` performance gate remains closed. This experiment does not reopen it and will not publish physical HBF QPS/P99 or bank/sense claims.

Use timing runs separately from trace/profiler runs and verify identical answers. Preserve source/build hashes, actual commands, raw outputs, failed configurations, tuning records and selected configuration. Repeat final timing runs in a coordinated window; concurrent GPU build/preparation cannot silently contaminate PCIe or host-memory timing comparisons.

## Decision rules

- A quality/resource violation disqualifies the performance comparison, not the entire research question.
- An established compatible resident method winning at this point eliminates a claim that external refinement is necessary here.
- A measured host-path gain is an engineering result. A modeled rank reversal is a conditional hypothesis. Neither establishes HBF superiority or controller necessity.
- No winner reversal only rejects the tested intervention/range; it does not reject every architecture or hardware configuration.
- Keep all three organizations in the comparison until the evidence and missing-baseline ledger are explicit.
