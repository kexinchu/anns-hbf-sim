# Joint grouping and bank placement: mechanism screen

Status: source/literature review and proposed falsification only. No fit, simulation or new numerical experiment. This is an implementable adaptation candidate, not an established new mechanism.

## Existing evidence and strongest prior

The current structural starting point is base-vector PCA within IVF cells, followed by recursive geometric packing and training-only bank placement (`BASE_PCA_ATTRIBUTION.md`). It beats the previously selected SET adaptation on the existing test: 749.151 versus 759.219 pages and 20.375 versus 20.846 us of conditional full-page service. Earlier SET reduces pages yet increases critical-bank load after the same bank-placement routine (`HYPERPAGE_ADAPTATION.md`). This motivates a service-aware objective, but does not establish a novel optimizer or show an unfixable problem with alternating optimization.

The matched two-million-swap control improves each arm's fitting cohort and worsens the other cohort. Therefore optimizing empirical connectivity harder is not evidence of generalization. Keep full-train exposure and finite-cohort specialization distinct; see `TRAIN_ORACLE_INTERPRETATION_REVIEW.md`.

Primary prior work already covers much of the proposed abstraction:

- [HyperPage, paper](https://arxiv.org/html/2611.16149v1) and [author implementation](https://github.com/zhangshea/HyperPage) express page-layout optimization using access-set connectivity under fixed capacity and unchanged search semantics. Its SET refinement is an existing grouping baseline; the current IVF adaptation omits graph edges and adapts its workload.
- [Koyuturk, Hypergraph Based Declustering for Multi-Disk Databases, original technical report](https://www.cs.bilkent.edu.tr/tech-reports/2000/BU-CE-0017.pdf), later [Information Systems article](https://doi.org/10.1016/j.is.2003.08.003), models queries as hyperedges and optimizes parallel response cost governed by the most loaded partition, with capacity constraints and iterative refinement. Substituting bank for disk does not make per-query maximum-load optimization new.
- [Rush et al., HiPC 2016, author PDF](https://faculty.cse.louisville.edu/nihat/papers/HIPC2016.pdf) combines access-correlation learning, graph coloring and bin packing to distribute correlated blocks across parallel storage resources. Thus learned page co-access plus capacity-constrained bank coloring is a prior-compatible composition.
- [John, Data Placement Schemes to Reduce Conflicts in Interleaved Memories](https://doi.org/10.1093/comjnl/43.2.138) directly studies placement for memory-bank conflicts. Bank awareness itself is not a contribution.

This focused search does not prove that a particular combined HBF implementation already exists. It does rule out broad novelty claims for hypergraph grouping, maximum-bank objectives, learned coloring, or their ordinary combination.

## One implementable candidate

Let P map records to full pages and B map pages bijectively to fixed physical slots. For each unchanged training candidate set q, maintain distinct touched pages, their per-bank counts n(q,b), per-channel response bytes D(q,c), and protocol commands N(q,c). Whole-page output uses 4096 bytes per touched page. A sector-response experiment must instead derive bytes and commands from actual offsets and masks; never transfer a full-page fitted score into that model unchanged.

Use a declared screening objective in time units:

    L(q) = max( max_b t_sense*n(q,b),
                max_c response_wire_bytes(q,c)/response_rate(c),
                max_c request_wire_bytes(q,c)/request_rate(c),
                max_c max(0,N(q,c)-1)*issue_interval(c),
                total_final_write_bytes(q)/final_write_rate )
    minimize lexicographically (mean_q L(q), mean_q distinct_pages(q)).

This exposes both sense and channel/command resources without arbitrary additive double counting. L is a resource lower-bound surrogate, **not latency prediction**: it omits finite queues and causal scheduling. Exact fixed-policy event replay remains the validation gate, with the same protocol, RX, storage and bank constraints for all competitors. A proxy win with a replay loss is a failure.

The one candidate proposal is a bounded compound move: swap two records between full pages, and simultaneously exchange the physical slots of one affected page and one other page. The latter is a whole-page swap, so page capacities and bank quotas remain exact. Score every query incident to any affected page, including all the other records on those pages. Evaluate neither just the sampled query nor just the two moved records. Accept on the joint score; fixed deterministic ties and proposal budget are frozen before validation.

Start from the same base-PCA layout and trained-bank map. Use geometry-local and training-incidence proposal sources already available to the comparators. Any geometry restriction, freeze-uncovered policy or acceptance regularizer must be identical across comparator and candidate; it is not a free generalization advantage. Runtime has one static shared layout, no query-specific relocation or changed candidates. This is implementable with inverted record/page query memberships and incremental counts. Offline search expense and physical layout metadata must still be reported.

## Required strong combination and residual

The existing greedy bank routine scores a candidate bank using the maximum and sum of current load across the page's member queries, not the exact change in mean per-query critical-resource cost. Merely replacing that heuristic could explain a gain. Therefore the strong combination must include:

1. Existing geometry/SET plus ordinary capacity-constrained bank coloring.
2. Alternating record swaps at fixed B and whole-page slot swaps at fixed P, both using the **same joint score, same starting map, proposal sources and training data** as the compound candidate. Charge objective evaluations or touched query-incidences, not merely outer iteration count: a compound trial performs more work.
3. A conventional FM/KL-style best-prefix pass permitting temporary non-improving moves and rollback to its best prefix, within the same budget. Strict one-step ascent is too weak a comparator for a claimed coordination barrier.

The falsifiable residual is narrow: a real trace exhibits a jointly beneficial record/slot exchange which neither coordinate move accepts in isolation, survives ordinary best-prefix refinement at matched work, and improves unseen-query event replay. Archive the actual involved records/pages, before/after memberships, affected query set, resource counts, both coordinate scores, compound score and causal replay. No such witness has been established by this review. A toy coordinate-descent trap would explain a search heuristic, not establish an HBF-specific mechanism; a favorable local witness alone would not establish generalization.

If stronger alternating/FM reaches the same result, label the finding an ordinary optimizer improvement or close this candidate. Even if compound search wins, its larger neighborhood is familiar optimization machinery; novelty would require further evidence of a distinct systems residual. Do not rename the combination a new partitioner.

## System gate before promotion

`t2i_conditional_phase_summary.json` records batch1 native producer 866.829 us versus roughly 20 us modeled raw service. For the serial reference, the maximum contribution available to layout alone is H/(P+H+other); a fractional raw saving r contributes at most rH/(P+H+other), before added overhead. Thus even a visible raw-stage improvement may be immaterial end to end. This is a conditional bound, not a measured combined execution; refinement, descriptors, physical receiver and scoring remain necessary costs.

Preserve the native workload and quality contract. First determine whether an independently verified compatible faster producer changes this share; do not choose a cheaper workload only after seeing weak layout impact. Jointly changing code precision or candidate width would introduce a different system experiment and require IVF-PQR/ordinary precision-versus-rerank controls. It is not evidence for the grouping/bank candidate above. No such expansion is proposed here.

Promotion requires an untouched-query gain against the strongest compatible combination, with fixed native candidate semantics, unchanged quality and resource budgets, followed by a credible end-to-end contract. Partial HBF service wins may remain useful explanatory evidence without being sold as an end-to-end design success.

## Native deployment feasibility and coverage matrix

The root's hardware audit distinguishes T2I10M on the A6000 (about 50.9 GB total GPU memory; its roughly 8 GB raw vectors fit) from the 1B workload on the 8 GB laptop GPU with a nearly full PQ allocation. T2I is evidence about layout generalization, not proof of a capacity-constrained HBF deployment. An arbitrary one-billion-entry 32-bit physical map costs about 4 GB before auxiliary structures; it cannot be credited for free in the latter system. The abstract compound proposal above is therefore not yet a feasible 1B design.

The implementable constrained control is **within-list grouping with co-ordered PQ/raw records, plus a compact per-list page-address permutation**. The producer's selected list-local rank directly identifies its raw record; preserve original IDs in the existing format and exact tie behavior. A page mapping must be a true permutation within that list's allocated page extent. For example, `physical = base + ((a*logical_page+b) mod L)` with `gcd(a,L)=1` preserves all L slots without padding; bank/channel derive from that physical address. Its expressiveness is limited and it is not an arbitrary bank coloring. Freeze treatment of partial pages, crossing records and per-file extents. A rule over a padded power-of-two domain must charge padding or use a verified bijection; it cannot silently allocate extra slots. Query-independent co-ordering and compact address arithmetic are conventional controls, not claimed inventions.

| Desired capability | Strong existing/ordinary coverage | Remaining testable question |
|---|---|---|
| Co-locate jointly requested records | Geometry, SET/hypergraph connectivity | Does refinement improve unseen queries beyond base-only grouping? |
| Spread co-read pages across resources | Hypergraph declustering; correlation coloring/bin packing | Does a joint proposal beat same-objective alternating/FM at matched work? |
| Avoid a large record-ID map | Co-order PQ and raw records within IVF lists; simple address permutations | Does the constrained address family retain useful service benefit within the real memory budget? |
| Remove host candidate round trips, coalesce requests | [BaM](https://arxiv.org/abs/2203.04910) provides GPU-initiated storage with fine-grained request coalescing; [CAM](https://wangzeke.github.io/doc/cam-ICDE25.pdf) studies asynchronous GPU-initiated, CPU-managed batching | Does a concrete HBF endpoint expose a measurable residual after ordinary queueing/coalescing? The current receiver remains hypothetical. |
| Reduce ANN raw reads and rerank work | [FusionANNS](https://www.usenix.org/conference/fast25/presentation/tian-bing) combines multi-tier filtering, heuristic reranking and I/O deduplication | Is there a quality-preserving benefit beyond those compatible controls, with producer/selection costs included? |

For the compact native design, match both grouping and bank rule families across all arms: base geometry plus tuned-on-training compact rule; SET/ordinary grouping plus the same compact rule; alternating optimization within those same restrictions; then the compound candidate. An unrestricted directory-backed map may be reported only as a separately budgeted upper reference, not the deployable baseline or free oracle. Fit all compact rule parameters on training and charge descriptor/address conversion, original-ID recovery, directory bytes, padding and any extra sector requests. Equal page count does not guarantee equal sector or command count when record offsets change.

This gives a native control point—the list-local candidate position to physical sector descriptor conversion—that can be implemented without claiming a physical HBF API. At present the evidence supports an engineering feasibility/control study, not an uncovered new mechanism. A compact implementation that wins against these controls could establish deployable value; it would still need a separate novelty argument and the end-to-end gate above.
