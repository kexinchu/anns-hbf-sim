# Independent review: closest mechanisms and residuals for eight HBF–ANNS routes

2026-11-23. First round; no other reviewer reports read. No experiments performed. Every workload and residual below is proposed, not observed. This is a bounded primary-source screen, not proof of novelty or exhaustive absence of prior work.

## Common interpretation and comparison contract

The OCP v0.7.0 specification provides the following anchors: §4.6 describes channel address mapping and configuration-derived bank/die interpretation; its example uses 4 KiB device units. §11.2 recommends concurrent channels and coordinated same-page-number writes within a die for maximum performance. §11.4 says HBF does not perform GC or transfer active data; wear-leveling remapping can be host- or base-die-controlled. Optional scratchpad is product-specific (§11.3). These are interface facts, not measured ANNS performance. They do not establish application control of bank-buffer residency, page-sense reuse, or preemption. [OCP specification](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/)

Below, **P** means independently accessible representation/page groups; **M** means verified placement-to-resource mapping; **W** means verified write/reuse rules and host-managed live-data relocation; **Q** means calibrated resource contention/service times. P/M/W/Q are hypotheses to validate for one coherent HBF configuration. No mixing peak bandwidth from one device with latency or parallelism from another. Conventional NAND shares page, erase, and contention issues; block SSDs often obscure their control boundary, while open-channel/ZNS interfaces expose parts of it. HBF-specificity must be demonstrated in the interface or changed optimum, not inferred from the name.

All baselines match metric, top-k, recall target (including difficult-query slices), filtering, freshness and consistency, arrival trace, and latency SLO. Charge peak HBM/DRAM, routing/codes, ID maps, cache, queues, transfer buffers, replicas, free capacity, overlapping old/new indexes, and all build/maintenance/read/write work. Report queueing-inclusive P99 and sustained throughput. An index family that cannot fit is explicitly infeasible; it is not silently given more memory. Compare each algorithm on the **same HBF model** for mechanism attribution, then separately compare tuned GPU+SSD deployments for practical value. Different graph/IVF layouts are competing baselines, never a fictional super-composition.

## A — Progressive precision acquisition

**Scenario.** Static 100M–1B image embeddings, 768 dimensions, top-10 recall ≥0.95; 16–32 GiB usable HBM, cold fine representations, 1–32 concurrent queries. Coarse codes fit; final precision does not.

**Overlap.** [RaBitQ-SSD](https://arxiv.org/abs/2610.02652) already retains code prefixes in memory, prunes with probabilistic bounds, stores remaining components externally, and overlaps pruning with asynchronous reads. [Extended RaBitQ](https://arxiv.org/abs/2409.09913) provides variable-bit accuracy/space tradeoffs. Prefix-to-detail is therefore directly covered at the architectural level. Neither citation establishes arbitrary multistage HBF bit-plane layouts as already implemented.

**Baseline family.** Split-RaBitQ with page-coalesced reads and tuned pipeline; separate GPU IVF-PQ/IVF-RaBitQ configurations with richer resident codes and one final rerank. Permit trading saved metadata/queue memory for stronger codes. Preserve equal available threshold information.

**Residual and placement.** Generic composition; potentially a generic information-acquisition tension amplified by HBF. Under P+Q, a split chosen jointly with physical page grouping might trade fewer information bytes for more sense rounds. Index codec/layout and runtime can implement this; no FTL is intrinsically required. SSD has the same issue.

**Falsifier.** Use one held-out workload and trace legal dependencies: compare direct rerank, single split, and additional stages. Count unique cold pages and decision stalls, not just candidate removals. Invalidate if a stronger one-stage representation matches quality and latency within the same total budget, or if each refinement still touches the same physical pages. A favorable oracle is only an upper bound.

## B — Coarse pruning and regular scans

**Scenario.** Static 1B 128-dimensional vectors, batches 1/32/256, recall ≥0.95, strict online P99; compressed lists exceed HBM but fit HBF. Queries expose enough partitions to fill channels.

**Overlap.** [SPANN](https://www.microsoft.com/en-us/research/publication/spann-highly-efficient-billion-scale-approximate-nearest-neighbor-search/) uses memory-resident navigation, disk posting lists, boundary replication, and query-dependent pruning. [GPU IVF-RaBitQ](https://arxiv.org/abs/2602.23999) explicitly targets an efficient GPU compressed scan/search pipeline. More regular work instead of minimal comparisons is established GPU/index practice.

**Baseline family.** Independently tune IVF-PQ, IVF-RaBitQ, and SPANN-style list layouts with batching, asynchronous reads and GPU top-k; retain a graph-family competitor such as pipelined DiskANN. Do not force every method to scan the same candidate set when recall-equivalent algorithm comparisons are intended.

**Residual and placement.** Generic open tension amplified by HBF, with possible explanatory value: under P+Q, the best pruning level might reverse because sparse acquisition/decision overhead exceeds the cost of extra regular scan work. No new physical command is needed. SSD has the same tradeoff, with different constants. Primarily index/runtime work.

**Falsifier.** Sweep partition granularity and precision at matched recall, including encoding, routing, selection and buffering. Invalidate the proposed mechanism if ordinary tuned IVF already occupies the frontier, extra scans bottleneck GPU compute, or the apparent win depends on large offline batches that violate the arrival/SLO regime. A measured crossover could remain a useful characterization even without a new index.

## C — Layout around search progress

**Scenario.** Static billion-scale graph, 96–384-dimensional vectors, very small query batches, limited resident PQ, high recall; dependent graph expansions dominate proposed latency.

**Overlap.** [AiSAQ](https://arxiv.org/abs/2404.06004) moves compressed navigation information to storage. [DiskANN++](https://arxiv.org/abs/2310.00402) explicitly couples graph-page packing with asynchronous page search. [Starling](https://arxiv.org/abs/2401.02116) jointly optimizes disk layout/search. Recent [HyperPage](https://arxiv.org/abs/2611.16149) learns page grouping from traversal logs under a memory budget. Co-locating useful navigation data is directly covered; a particular bounded multi-hop replicated record still needs a precise coverage comparison.

**Baseline family.** AiSAQ-style neighbor-code records; separately Starling/DiskANN++ page layouts with their compatible searches; separately trace-trained layout with held-out logs. Compare cache-versus-replica allocation and account for reduced graph capacity.

**Residual and placement.** Generic layout/dependency tension; conditional HBF-specific tension only under M+Q if grouping nodes to advance a search conflicts with parallel physical service across banks. This is stronger than claiming fewer pages. Index layout plus host mapping suffice initially; device assistance is optional.

**Falsifier.** Construct from actual traversals a pair of frontiers with equal useful information where page-minimizing placement increases critical-path bank serialization. Compare striping and legal topology-aware layouts at identical replication bytes. Reject if independent queries hide the rounds, neighbors do not fit, learned gains fail on unseen queries, or ordinary page packing plus striping removes the residual. SSD graph search has the same dependence problem.

## D — Schedule ready work, merge reads, bound concurrency

**Scenario.** Fixed IVF or graph layout, bursty 16–128 concurrent retrievals, some shared pages, GPU rerank concurrent with retrieval; top-10 recall ≥0.95 and a finite end-to-end P99 target.

**Overlap.** [PipeANN](https://www.usenix.org/conference/osdi25/presentation/guo) overlaps search computation and SSD I/O across steps. Its algorithmic changes are not identical to a ready-only scheduler. RaBitQ-SSD covers another pruning/I/O pipeline. Official [cuVS CAGRA](https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/cagra) supports persistent search and configurable GPU use; launch amortization is therefore a strong existing baseline, not automatic novelty.

**Baseline family.** Native pipelining for the chosen index plus independent-query concurrency; bounded microbatching; same-version page-read coalescing and cache; separate tuned persistent GPU execution where supported. A CAGRA kernel cannot simply be inserted into an arbitrary disk graph algorithm without adaptation.

**Residual and placement.** Generic composition unless Q reveals a nonseparable choice: emitting an extra ready HBF read blocks a critical later GPU phase, while byte-only admission mispredicts service demand. HBF specificity would require actual resource visibility/control beyond generic queue limits. Host/runtime placement is natural; SSD pipelines face the same queueing issue.

**Falsifier.** Fix legal readiness, replay realistic arrivals, compare request-count, byte, and per-resource credits with work-conserving fair queues. Coalesce only identical versioned reads and count fan-out storage. Reject if ordinary concurrency limits/pipelining recover the gain or cache/common-read hits are rare. Reduced page traffic alone does not establish lower tail latency.

## E — Stable base and mutable delta

**Scenario.** 100M–1B embeddings, 1% daily churn plus short update bursts, concurrent queries, declared update visibility bound, recall ≥0.95; enough reserved capacity for one bounded merge window, not an uncharged second full index.

**Overlap.** [FreshDiskANN](https://arxiv.org/abs/2105.09613) provides streaming updates with a memory/disk design and merging. [SPFresh](https://arxiv.org/abs/2410.14452), SOSP 2023 despite its later arXiv date, uses local partition splitting/reassignment and directly challenges expensive global rebuilds. These are alternative update organizations. [ZNS](https://www.usenix.org/conference/atc21/presentation/bjorling) already advocates integrating application placement and reclamation rather than merely moving an FTL upward.

**Baseline family.** FreshDiskANN-style base/delta with incremental merge and paced zone-aware output; separately SPFresh-style local rebalancing over a legal update substrate. Both get version publication/reclamation and equal durability/freshness semantics; do not compare a fresh proposal against stale rebuild-only service.

**Residual and placement.** Generic composition with a conditional interface tension under W+Q: synchronize semantic obsolescence with physical relocation while query-optimal packing and coordinated write formation disagree. This may avoid double movement, but ZNS makes the idea itself nonexclusive to HBF. Index compactor and host allocator can coordinate; FTL is not predetermined.

**Falsifier.** Compare actual update streams with lifetime-aware zone placement, paced compaction, and matched spare capacity. Measure all moved bytes plus search degradation and publication lag. Reject if ordinary zone-aware compaction eliminates duplicate movement or a local-update family dominates. One merge-boundary tail spike is not enough to justify a new architecture.

## F — Stable IDs, fine updates, out-of-place placement

**Scenario.** Graph with small adjacency changes and stable vector payloads, skewed continuous inserts/deletes, tight freshness, 16–32 GiB metadata/cache budget. Start at 100M and scale only after mapping capacity is feasible.

**Overlap.** [OdinANN §3.2–3.3](https://www.usenix.org/system/files/fast26-guo.pdf) explicitly uses out-of-place fixed records, spare slots, ID-to-location mapping and per-record concurrency. Its search does not promise one atomic whole-graph snapshot. Its GC-free slot reuse is a logical-record result over SSD writes, not physical NAND erasure elimination. [LSM-Vec v3](https://arxiv.org/abs/2505.17152v3) already separates graph edges from vector storage, absorbs edge changes out of place, and reorders vector pages for locality.

**Baseline family.** OdinANN-style allocation over a legal HBF write/reclamation layer; separately LSM-Vec-style graph/vector separation with bounded compaction. An IVF alternative is SPFresh. Charge both logical and physical amplification, full ID maps, old versions and free space.

**Residual and placement.** The broad route is directly covered. Conditional interface-specific tension under W+M+Q remains in preserving search locality while accumulating legal physical writes and reclaiming independently updated records. SSD and open-channel flash already face this. A useful contribution must show why the existing logical and physical policies cannot coordinate cheaply under the selected budget.

**Falsifier.** Replay inserts with the same visibility semantics; compare separate versus coordinated logical/physical allocation. Reject if a straightforward append/segment cleaner or graph/vector split matches the result. If the proposal needs stronger snapshots, first upgrade every baseline and charge the cost. Best initial locus is index plus host allocator, not automatically firmware.

## G — Isolation with stable physical placement

**Scenario.** 4–16 tenants, different vector dimensions and recall targets, small interactive reads plus one sustained updater; fixed layouts; per-tenant P99, minimum goodput and freshness targets.

**Overlap.** [FlashBlox](https://www.usenix.org/conference/fast17/technical-sessions/presentation/huang) already exposes the conflict between channel/die isolation and uniform wear. GPU sharing mechanisms and CAGRA resource controls overlap GPU admission; these do not alone provide cross-resource ANN guarantees.

**Baseline family.** Static resource partition where placement permits, versus work-conserving weighted fair admission with per-tenant cache quotas and bounded maintenance; pair each with tuned GPU spatial/time sharing. A fixed layout may prevent channel partitioning; report that limitation instead of secretly relocating the baseline.

**Residual and placement.** Generic multi-resource scheduling tension amplified by HBF; conditional specificity under M+Q if external traffic quotas fail to predict internal service contention and HBM pressure jointly. Standard SSDs also hide internal contention. Runtime is sufficient for observable resources; unavailable telemetry makes stronger device claims unsupported.

**Falsifier.** Compare calibrated service-demand admission against simple per-tenant credits under mixed query/update traces. Hold quality and admitted load fixed; count rejected/delayed work. Reject if static partition or ordinary fair queues meet the same SLOs, if stronger isolation merely sacrifices throughput, or if service demand is unobservable. A convincing output may be a feasibility boundary rather than a winning scheduler.

## H — Temporary replicas for persistent hotspots

**Scenario.** Read-heavy serving with a hotspot larger than its HBM allowance, lasting minutes rather than milliseconds; shared index versions, limited replica headroom and bounded updates. Many hot pages map onto a subset of resources despite normal striping.

**Overlap.** [MOST](https://www.usenix.org/conference/fast26/presentation/tu), FAST 2026, dynamically mirrors hot data and routes reads to balance storage load. This directly covers the broad replica-versus-migration idea. SPANN's boundary replicas are for search coverage; they are not equivalent to interchangeable physical copies for load balance.

**Baseline family.** HBM cache with adaptive admission; separately static striped placement plus hot-page mirrors and shortest-queue routing; separately bounded migration. Give replicas the same total capacity and write budget, and compare a larger cache where the resource trade is legal.

**Residual and placement.** Generic composition. Conditional HBF mapping/write tension under M+W+Q only if a replica can be placed on an independent bottleneck resource and remains beneficial after creation, version synchronization, and retirement. No assumed bank-buffer lease. Host index indirection/allocator can manage copies; device placement is needed only if the relevant mapping is hidden.

**Falsifier.** Sweep real hotspot lifetime and working-set size. Compare total saved queuing/service time with copy and reclamation interference, including cold tenants. Reject if cache captures the hot set, striping already balances it, independent placement is unavailable, or the hotspot ends before amortization. NAND/SSD replication already faces the same capacity/write costs.

## Conclusion and search limits

No route currently establishes a new mechanism or measured HBF advantage. A/C/E/F have particularly direct prior overlap; D/G are generic systems problems without a demonstrated residual; H must confront MOST; B could support a useful crossover/measurement contribution without claiming a new pruning idea. Conditional residuals exist for all, but depend on different P/M/W/Q facts. None logically forces FTL work first.

This review verified public source pages and selected specification/paper passages, with emphasis on 2021–2026 ANNS, GPU implementations, ZNS, isolation and replication. Some recent arXiv work is prepublication and not independently reproduced. Baseline compatibility proposals are reviewer deductions, not claims that these combinations already ship. No SSD result has been converted into an HBF performance claim.
