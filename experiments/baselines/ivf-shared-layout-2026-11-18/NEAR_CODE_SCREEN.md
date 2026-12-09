# Near-HBF compressed-code scoring: strongest-composition screen

2026-11-18. Literature and source inspection only; no experiments or numerical analysis executed locally or remotely by this reviewer. This is a bounded rejection screen, not a positive proposal.

**Decision: KILL the narrow candidate that near-HBF residual-PQ scoring requires a new per-IVF-list LUT distribution mechanism.** Existing factorization and compact IMI tables remove the alleged intrinsic requirement to send a complete query-dependent LUT for every probed list. Near-flash PQ scoring is itself established precedent. There is no measured same-budget counterexample beyond their compatible composition, and no qualified replacement design follows from this screen.

## Verified primary precedents

| Primary source | Verified mechanism | Scope relevant here |
|---|---|---|
| [Faiss implementation notes](https://github.com/facebookresearch/faiss/wiki/Implementation-notes#precomputed-tables-in-ivfpq) | Residual-L2 precomputation, CPU mode 2 for MultiIndexQuantizer, separate GPU controls | List-dependent table construction already has a standard algebraic optimization; CPU mode 2 should not be casually asserted to be an installed GPU feature. |
| [Faiss v1.14.1 source](https://raw.githubusercontent.com/facebookresearch/faiss/v1.14.1/faiss/IndexIVFPQ.cpp) | `initialize_IVFPQ_precomputed_table`, query-global inner-product table, compact IMI component tables, and `precompute_list_table_pointers_L2` | Both materialized list tables and pointer-based combination are existing implementation choices. |
| [Proxima](https://arxiv.org/html/2312.04257), hardware section | PQ codebook/ADT generation, queue-local ADT lookup and accumulation, accurate raw-distance computation, and NAND data allocation | It is a graph-search accelerator, not this IMI engine, but directly establishes compressed-code scoring near 3D NAND. Its mechanism is compatible prior art, not a measured HBF baseline. |
| [HAVEN](https://arxiv.org/html/2603.01175), architecture section | GPU/HBM coarse and PQ work; HBF near-storage raw reranking | Moving raw reranking near HBF is already covered. Extending the compute placement to PQ still needs a residual beyond near-flash PQ precedent. |
| [FLINT](https://arxiv.org/abs/2608.25062) | HBF burst-buffer coalescing/pipelining, refresh isolation and read-only translation for LLM inference | Relevant substrate controls; this is not an ANNS PQ accelerator. Do not confuse it with the unrelated Fixed-budget Late Interaction paper also called FLINT. |

Exact-name searches for **EnANNS** did not locate a verifiable relevant primary paper. This name is not used as evidence. The absence of a search result is not proof no such work exists; an exact title/DOI would be needed before citing it. Proxima supplies the verified near-NAND PQ precedent needed for this screen.

## Why the claimed LUT barrier is not intrinsic

Let a residual-PQ reconstruction be `c_l + p(z)`, where `c_l` is the coarse centroid and `p_m[z_m]` is the codeword for subspace m. The ordinary L2 identity is

`||q - c_l - p(z)||² = ||q-c_l||² + Σ_m (||p_m[z_m]||² + 2<c_l,m,p_m[z_m]> - 2<q_m,p_m[z_m]>)`.

The query-dependent term is shared across lists. The centroid/codeword cross term and codeword norm are static. A per-list scalar supplies the coarse distance. Consequently a device can combine resident static table entries with the query-global table; full per-list dynamic LUT transmission is not logically required. Floating-point accumulation order may change near ties, so numerical equivalence needs a tie-aware check or explicitly matched arithmetic.

Faiss mode 2 requires a MultiIndexQuantizer with the residual subquantizer count divisible by the coarse subquantizer count. It stores `coarse_ksub × residual_M × residual_ksub` entries, rather than one residual LUT for every Cartesian-product cell. The list key selects component-centroid slices. Its pointer path additionally demonstrates that materializing every combined list table is not mandatory. These are source-confirmed algorithms, not a claim that a stock HBF controller implements them.

For the stated IMI2x10/PQ8x4 setting, the standard aligned subspaces satisfy the divisibility condition. Confirm actual serialized quantizer type, residual flag, transforms and dimensions before deployment. A custom per-list rotation/codebook could break the compact component sharing, but no such workload has been established here; inventing one to evade the baseline would change the question.

## Strongest compatible composition comes first

The admissible baseline is ordinary IMI routing plus factorized residual-PQ scoring, with static component tables accessible at the scoring logic, one query-global LUT per active query, bank-striped list/code pages, bounded buffering and ordinary asynchronous issue. Use near-storage lookup/accumulation and exact global top-R selection with charged local summaries and merge work. Fetch raw vectors only after the declared approximate shortlist is complete, or compare the existing legal progressive alternative with its bounds and feedback costs.

This composition is an engineering reference assembled from compatible known mechanisms; it is not a claim that one cited system already ships the entire combination. Test it against HBM-resident 4B/6B codes, external sparse refinement and dense stronger-code streaming under the same routing, quality, total memory, compute/area and power envelope. A near-storage design must not receive additional SRAM, ports, selection engines or bandwidth for free while its software baseline is constrained to an artificially weak code.

The following ordinary choices must be available before claiming a new conflict: static-table replication versus shared table caching; query LUT broadcast versus query placement; precombined per-list LUTs versus two-table lookups; whole-list versus page-level scheduling; local top-R followed by global merge; and standard density-based sparse/dense access selection. Their costs are real, but a cost is not a novel residual until the best compatible choice demonstrably fails.

## Explicit hardware assumptions and accounting

No HBF silicon performance is measured. The proposed execution placement assumes logic can read code-page outputs, access SRAM tables, perform enough lookup/add operations, retain concurrent query contexts and communicate candidate summaries. Actual HBF interfaces, SRAM capacity/ports, power, compute rate and table distribution bandwidth must be specified; Proxima's hardware numbers cannot be transplanted into this model.

Use symbolic resource demands until a remote matched-trace calculation is authorized:

- One query LUT: `M × K × bytes_per_entry`, multiplied by actual retained query replicas.
- Static IMI table: `coarse_K × M × K × bytes_per_entry`, multiplied by actual physical replicas; partial caches add misses and contention.
- ADC over S scanned records: M code selections and accumulation terms per record; factorized lookup may need both query and static entries unless precombined.
- Per-list setup: either combine `M × K` entries, or select component-table pointers and perform split lookups during scanning; include the coarse scalar and descriptor.
- Local selection: retain enough candidates to preserve the requested global top-R, then charge all candidate IDs, scores and merge work. Merely returning local top-k when global rerank width is R can change quality.
- Code and raw traffic: count physical pages for the actual selected lists, not dense byte totals alone. Joint code/raw service consumes the same bank/channel and output resources.

No numerical demands or speedups were calculated here. Existing kexin traces may supply S, active-list lengths and page requests only through remote analysis. The already reported roughly two-million scanned-record regime is not substituted for a new same-query measurement.

## Residual and stop rule

The remaining engineering questions are whether table capacity/ports, concurrent query contexts, selection or raw/code contention dominate after factorization and ordinary scheduling, and whether near-code placement helps the whole application under real GPU interference. None currently has a matched minimal counterexample. Do not relabel those open questions as a new architecture.

Stop this candidate now as a novelty claim. Reopen only with an actual trace showing a consequential failure of the complete factorized near-code baseline at equal resources, together with a mechanism that uses information/resources the baseline could legally use and survives their cost. A positive comparison against GPU code scanning alone would establish deployment value, not the missing novelty.

## Causal-trace follow-up: what the current diagnostic motivates

Source inspection of `analyze_causal_trace.py` supports a narrower conclusion than “the remaining pages are unavoidable”: many staged pages cannot be excluded by their recorded page bound even using the final threshold reached by that instrumented execution. The classifier uses the native final threshold, while the exact top-10 threshold over all scanned records is separately computed. Add an offline comparison against that exact scanned-set threshold to distinguish weak bounds from a loose attained threshold; it remains a future-information diagnostic. Scanned-set top-10 is not corpus top-10, and classifying a page by its best scanned occupant conservatively includes memory-pruned occupants.

The strongest existing sparse-refinement test is official Split-RaBitQ with a resident-prefix sweep and external suffix/ex-code refinement on the same partition and paired queries, preserving the chosen tie-aware quality target and charging all per-vector factors, code pages, scoring and admission. Compare longer resident prefixes, sparse refinement, whole-list stronger-code streaming and their ordinary density selector. Fixed-ready weak-code/raw is only one baseline. A final-bound failure rate does not establish a new controller opportunity or certify that those reads are necessary under another representation.
