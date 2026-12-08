# Per-list precision allocation: prior-composition screen

2026-11-18. Primary-paper/source verification only. No experiments, local calculations or codec modifications performed.

**Decision: do not promote per-IVF-list 4/6/8-bit PQ allocation as a new core design.** The exact proposal was not found verbatim in one verified paper, but its proposed mechanism is a straightforward composition of adaptive quantization, workload-sensitive quality objectives, ordinary budget allocation and precision-specialized kernels. No concrete constraint currently defeats that composition. Stop the novelty branch; an implementation could still be useful deployment tuning if separately justified.

The distinction matters: related papers allocate bits along different axes. It would be incorrect to claim that VAQ or ScaNN already implements this exact per-list representation. It is equally incorrect to infer a new systems contribution merely because none uses precisely this combination of labels.

## Verified precedents and their actual scope

| Primary reference | What it covers | What it does not establish |
|---|---|---|
| [VAQ: Fast Adaptive Similarity Search through Variance-Aware Quantization, ICDE22](https://www.paparrizos.org/papers/PaparrizosICDE22.pdf), Algorithm 2 | Variable subspace dictionary sizes and bit-budget allocation based on informativeness/variance, with lower/upper bit constraints | Allocation axis is dimension subspaces, not an across-IVF-list global HBM budget. |
| [Locally Optimized Product Quantization, CVPR14](https://www.cv-foundation.org/openaccess/content_cvpr_2014/papers/Kalantidis_Locally_Optimized_Product_2014_CVPR_paper.pdf), Sections 4.1–4.4 | Residual quantizers, rotations and decomposition adapted to coarse cells; component-wise optimization for a multi-index to control metadata | It does not by itself establish different stored bit widths for different inverted lists. Its multi-index metadata warning is directly relevant to avoiding a codebook/rotation for every Cartesian cell. |
| [Quantization Beyond Uniform Bit Allocation](https://arxiv.org/html/2608.19388), Section 3 | Greedy allocation under a fixed budget using held-out retrieval recall and cached quantizer configurations | Its buckets are contiguous **dimension** groups. They are not IVF lists; do not report this as direct per-list precedent. |
| [ScaNN / Anisotropic Vector Quantization, ICML20](https://proceedings.mlr.press/v119/guo20h/guo20h.pdf), Section 3 | Score-aware distortion defined over a query distribution, emphasizing important query/vector pairs | Query-aware error weighting is established; this is not a stored per-list mixed-bit implementation or an HBF cost model. |
| [ANNS-AMP](https://arxiv.org/html/2606.07156), Sections 3–4 | Query-dependent precision prediction over clustered subspaces, bit-serial computation, precision-aware layout and scheduling | Primarily arithmetic/runtime precision, not the proposed static PQ code cardinality. Its allowed accuracy loss cannot be carried into a stricter matched-quality comparison. |
| [Official RaBitQ Library](https://vectordb-ntu.github.io/RaBitQ-Library/index/hnsw/) and [RaBitQ-SSD](https://arxiv.org/html/2610.02652) | Lower-precision estimates followed by selective extra-bit refinement; resident-prefix/external-record tradeoffs and adaptive admission | They establish progressive precision as a strong alternative, not proof of an identical per-list static allocator. |
| [cuVS IVF-PQ source](https://github.com/NVIDIA/cuvs/blob/main/cpp/include/cuvs/neighbors/ivf_pq.hpp) | Configurable PQ bits and per-cluster or per-subspace codebook generation | The exposed index bit width is a global parameter. Do not claim stock cuVS directly supports per-list mixed bit widths. |

## Strongest ordinary composition

For each list l, choose one stored format from the allowed set and keep that format uniform inside the list. Train the candidate codebooks on the same permitted data; either reuse global codebooks per width or charge any local-codebook variant. Build all quality/cost observations from the training workload, select on validation, and freeze before final confirmation.

An ordinary multiple-choice budget optimizer can select one format per list using measured scan cost, LUT/setup cost, expected raw-service contribution and empirical quality effects, subject to the complete resident-memory limit. Query frequency is an ordinary workload weight. Raw-service penalty is an ordinary system cost. Replacing reconstruction MSE with those measurements does not automatically create a new mechanism.

The compatible baseline should include:

- Uniform-format 4B/6B/8B options with tuned rerank widths and the same quality gate, including bounded-memory execution where needed.
- A simple frequency-weighted allocation, error-weighted allocation, and measured-cost allocation, not only a variance/MSE policy.
- Greedy marginal gain per byte and a multiple-choice budget solver; for quality or page-service interactions, full training-query evaluation plus ordinary local search over allocation changes.
- The same grouping of work by format, regular per-list GPU kernels and bounded scratch buffers that the proposed method uses.
- Resident-prefix plus sparse refinement, full-list stronger-code streaming, and a conventional density/cost selector, when those representations are feasible under the same resources.

This is a baseline composition, not a claim that a single library ships it. Implementing it would answer an engineering question. The paper contribution would need a specific remaining failure and a distinct resolution.

## Important semantic and systems traps

**Bits are not bytes.** The proposal chooses bits per PQ subcode while the current 4B/6B/8B shorthand describes bytes per vector at fixed subquantizer count. Preserve both values in the manifest. A 6-bit codebook is not generally a truncation/prefix of an independently trained 8-bit codebook; treating it as progressive requires an explicitly nested codec or separate training/storage.

**Quality is not additive by list.** Global top-R and recall depend on score comparability across formats and on competing records from several lists. Independently improving each list's reconstruction error does not prove that the merged ranking improves. Quantizer-dependent biases and ties need empirical controls. A list-local utility estimate is a heuristic; a stronger ordinary baseline can evaluate global recall and cost under the candidate allocation.

**Page and tail costs are also not additive.** Raw page coalescing, bank contention and concurrent-query GPU occupancy can couple allocation choices. This weakens a separable knapsack approximation, but does not by itself defeat existing optimization: full trace scoring and coordinate/local search are legal baselines. There is no actual minimal counterexample here where those controls fail.

**Regular kernels have a price.** Grouping probed lists by format adds descriptor construction, launches or dispatch, potentially smaller batches, separate LUT state and merge work. Charge those to both candidate and baseline. Full materialized score arrays are not necessary; tiled scans and bounded top-R merges are conventional alternatives. A slow prototype 6-bit unpacking path cannot establish an intrinsic precision tradeoff without a tuned control.

**Capacity includes the index around the codes.** Count codebooks at each width, list descriptors, alignment/tails, ID translation, score buffers, queries, retained candidates and runtime memory. The reported approximately 76 MB left by full-corpus 8B payload is before remaining metadata and workspace. It demonstrates a tight budget, not proven impossibility. A bounded-memory 8B scan must be checked before calling 6B the highest useful resident precision; if unavoidable metadata alone breaks the budget, report that exact reason.

## What the new native observation does and does not imply

Coordinator reports full-resident 4B/R60k versus 6B/R20k native GPU means of 0.471 versus 0.517 ms on 16 validation queries, with the broader quality check pending. These are coordinator-supplied measurements, not independently rerun here. They establish that raw-page reduction cannot stand in for end-to-end improvement. They do not establish that mixed allocation wins, that 6B is intrinsically slower, or that either configuration meets the eventual full confirmation quality gate.

Per-list allocation might improve this engineering frontier if a stable subset benefits from added precision while the rest does not. That is an empirical hypothesis already testable by the ordinary composition above. One should not start an expensive mixed-format implementation simply to rescue the novelty target after uniform precision becomes unattractive.

## Residual and promotion gate

No uncovered systems constraint or qualified design remains after this screen. In particular, “frequency/error/HBF-aware bit assignment with regular GPU list kernels” is not yet a new core contribution. Locality of allocation, one shared layout, and a global memory cap are sensible implementation constraints, but none has been shown to require a new principle.

Only reopen as research if real paired traces establish a consequential failure of the strongest ordinary allocation and execution controls, with a mechanism explaining and resolving that failure at the same quality/resource budget. A generic nonadditivity example or an allocator beating uniform precision is insufficient. If a normal cost-based allocator wins, keep it as deployment evidence and report where its benefit applies; do not rename it into an OSDI-level design.
