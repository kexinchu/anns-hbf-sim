# Independent hardware/interface review of eight HBF–ANNS routes

2026-11-23. This is a design review, not experimental evidence. No other review was read. Every workload below is proposed. OCP v0.7.0 is the interface under review; FLINT parameters are not imported. A documented interface is not a calibrated device or a guarantee that an ANN workload reaches peak bandwidth.

## Verified interface ledger

All section/page references below refer to the [OCP HBF v0.7.0 specification](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/), printed page numbers.

| Key | Verified contract and exact location |
|---|---|
| K1 | 64B host reads; 4KiB core logical units. §§4.1,4.6,5.3.1, pp.15,23,56. |
| K2 | Same-bank senses ordered; two cache buffers; third-page eviction warning. §5.3.1, p.57. |
| K3 | Host channel mapping; bank/die interpretation from configuration. §§4.6–4.6.1, pp.22–24; §5.7, pp.62–63; §5.9.2.1, pp.69–71. |
| K4 | AXI-ID ordering; cross-channel nonordering; regular/batch scheduling hints. §§5.3.1–5.3.2,11.2.1, pp.56–57,115. |
| K5 | Optional, host-managed scratchpad, separate from bank buffers. §§5.3.3,5.4.2,11.3, pp.57–58,116. |
| K6 | Complete 4KiB writes; consecutive block pages; page-zero auto-erase; completion after core write. §5.4.1, p.58; §11.5.2.6, p.122. |
| K7 | Same-address mixed-operation ordering; partial-write reads can error. §5.4.3, p.59. |
| K8 | No device live-data GC/migration; optional vendor wear leveling; host zone swap requires invalid data and no further reads. §§11.4–11.4.1, pp.117–118. |
| K9 | Host refresh obligations for retention/read disturb; avoid simultaneous same-die refresh/read. §11.5, p.118. |

**Reviewer interpretations:** No ledger entry grants buffer leases, pinning, atomic index publication, arbitrary physical remapping, or a byte-addressable mutable NAND abstraction. Random reads and random overwrites must not be conflated. Scratchpad capacity cannot silently increase an algorithm's HBM budget. Neither peak transfer bandwidth nor a software read request proves a new NAND sense. For mapping-aware policies, §4.6 gives a four-bank-bit/two-die-bit example, while §5.7 lists R1–R5 geometry/stripe inputs. Do not apply these as low byte-address bits. Require a concrete decoded configuration and trace; a numerical bank count lifted from another architecture is inadmissible.

NAND sensing, erase-before-rewrite, dependent graph reads, skew, and shared-resource interference predate HBF. The relevant difference is which obligations and controls cross the host/device boundary. Conventional block SSDs hide substantial physical management; [ZNS](https://www.usenix.org/conference/atc21/presentation/bjorling) already exposes write ordering and erase-unit concerns to host software while retaining device media management. Therefore “host now must manage it” is an adaptation problem, not by itself a new systems principle.

## Common evaluation contract

Proposed reference corpus: one billion 384-dimensional FP16 embeddings, top-10 recall at least 0.95 against exact current-version ground truth; one GPU, 32GiB HBM, 64GiB host memory, and a stipulated 2TiB aggregate usable HBF budget. These are study budgets, not a claimed product. Corpus/index choices must first survive the strongest compressed full-residency alternative. Count routing, codes, ID maps, GPU workspace, read buffers, cache, replicas, unused allocation space, old versions, rebuild peaks and refresh backups. Require identical filtering, freshness, durability/recovery contract and admitted query load; reject configurations exceeding any budget.

For every route, separate (i) **same-HBF mechanism baselines**, with identical legal interface, timing model and GPU, from (ii) **deployment alternatives**, tuned GPU/CPU+NVMe systems under explicit capacity, power/cost and memory constraints. Different graph and IVF layouts are separate competitors, not one impossible combined index. No cited SSD speedup transfers numerically to HBF. Future tests should report end-to-end p99 and sustainable QPS, not only saved bytes, alongside maintenance debt and per-query recall. No tests were run here.

## A — Progressive precision acquisition

**Scenario:** Static corpus, IVF routing and coarse code prefix in HBM, independently laid-out refinement codes and raw vectors outside HBM; concurrency 1–64. Candidate ambiguity varies sharply among queries. Select refinements while respecting the common quality gate.

**Coverage:** [RaBitQ-SSD](https://arxiv.org/abs/2610.02652) literally provides split codes, memory-resident prefixes, probabilistic candidate pruning and pipelined SSD requests. This overlaps the proposed information-acquisition mechanism closely. Multi-stage acquisition on another memory interface is an adaptation; a new stopping policy still needs a distinct residual.

**Baseline family:** Tuned split-code pruning plus asynchronous page-coalesced reads and exact reranking; separately, larger resident codes with fewer refinements, and direct rerank from a tuned fixed candidate set. Add full-page drain into an equal-budget HBM/software cache, followed by local refinement. Give each the same total code storage, prefix/cache memory and GPU time. Sweep prefix length and stopping conservatism rather than comparing against one weak quantizer.

**Interface/classification:** Generic composition, potentially a generic tension amplified by K1–K2. The hypothesis is that choosing information units by uncertainty conflicts with choosing physical units by service cost. That tension exists on SSDs too. Do not assume refinements are independently *sensed* merely because separately addressable. Lives in codec/index layout plus runtime; device changes are optional research extensions.

**Discriminator/falsifier:** Use the same candidates and legal page geometry to find queries where selective refinement eliminates cold page demand, versus queries where all candidates share already-demanded pages. Account for extra decision rounds and GPU launches. Invalidate the proposed contribution if tuned direct reranking or split-code pipelining matches the frontier, or if only transferred bytes improve while critical-path latency does not.

## B — Coarse pruning and regular partition scans

**Scenario:** Static clustered embeddings, concurrency 64–256, moderately selective IVF routing; many tiny sparse candidate kernels compete with a large regular scan. High throughput is needed without exceeding the p99 cap.

**Coverage:** [SPANN](https://www.microsoft.com/en-us/research/publication/spann-highly-efficient-billion-scale-approximate-nearest-neighbor-search/) supplies a memory/disk inverted-index design; [RaBitQ-SSD](https://arxiv.org/abs/2610.02652) directly contests full-list reading through within-list pruning. Dense GPU search is also a necessary alternative: official [cuVS CAGRA](https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/cagra) supplies GPU graph search and compression, but requires a residency/capacity check rather than being assumed to fit.

**Baseline family:** Separate tuned IVF-PQ/RaBitQ regular scans, split-code sparse scans, and compressed graph search; allow each batching, fused selection, bounded pipelines and caching. Tune partition count and nprobe at matched recall. Larger scans must pay both GPU arithmetic and temporary storage.

**Interface/classification:** Generic scan-versus-selectivity tension potentially amplified by a high read-supply/compute ratio; K1–K4 do not uniquely create it. Lives in index/kernel/runtime.

**Discriminator/falsifier:** On one real query set, sweep selectivity and concurrency while holding placement and recall fixed. Identify a reproducible region where reading additional records lowers whole-query latency through fewer decisions and better GPU execution. Kill an HBF-specific claim if the crossover is explained entirely by the same GPU kernel behavior on resident data, or if native tuned sparse search wins throughout. A useful crossover map remains a measurement contribution even if the proposed policy loses.

## C — Layout around search progress

**Scenario:** Static graph with degree 32–64, cold low-concurrency searches (1–8), adjacency plus compact neighbor codes and selected two-hop structure packed into bounded records. Reserve at most 10% extra corpus/index capacity for replicas.

**Coverage:** [Starling](https://arxiv.org/abs/2401.02116) literally combines an in-memory navigation graph, locality-reordered disk graph and block search. [PipeANN](https://www.usenix.org/conference/osdi25/presentation/guo) relaxes strict compute/I/O sequencing; this is a compatible scheduling idea, not proof it composes unchanged with every replicated layout.

**Baseline family:** Starling-style reordered/block graph with tuned navigation cache and beam width; separately native PipeANN layout/search; also a verified compatible reordered-plus-pipelined variant. Compare a same-sized HBM cache and static replicas before claiming replication benefit. All extra neighbor codes and redundant topology consume capacity.

**Interface/classification:** Generic dependency-versus-read-amplification tension; K1–K2 can change its optimum. No need for FTL control: offline index layout and runtime traversal suffice. A bounded subgraph does not imply that its vertices are useful before query-dependent distances are computed.

**Discriminator/falsifier:** Count causally eliminated read rounds, not merely fewer pages. Freeze query and candidate semantics for a mechanism comparison, then separately retune full indexes at matched recall. If pages bring many unused neighbors, or the strongest block search already exposes the same useful progress, invalidate the claimed residual. A contrived graph path is insufficient without occurrence in held-out queries.

## D — Schedule already-ready work

**Scenario:** Fixed IVF or graph layout, 32–256 concurrent queries with overlapping ready page sets; scarce HBM response buffers and variable GPU consumption. Merging requires matching object version and legal tenant sharing.

**Coverage:** RaBitQ-SSD's asynchronous pipeline and PipeANN cover substantial computation/I/O overlap. [FlashFQ](https://www.usenix.org/conference/atc13/technical-sessions/presentation/shen) combines fair queueing with throttled dispatch for limited flash parallelism. None establishes that arbitrary dependent ANN work is ready early.

**Baseline family:** Native asynchronous search, batching, exact outstanding-read deduplication, cache, bounded byte/request admission and fair dispatch; test compatible combinations within each fixed index. Include simple per-bank drain-first scheduling and full-page drain into an equal-budget HBM/software cache when mapping is available. Speculation is a separate baseline with its extra work charged.

**Interface/classification:** Generic runtime composition; conditional interface-specific opportunity under K2–K4 if *legal, already-ready* requests have avoidable scheduling conflicts. Buffer-residency clairvoyance or leases are unsupported. Host runtime can act before issuance; already-submitted work is constrained by the implemented interface.

**Discriminator/falsifier:** Construct arrival traces from complete searches; preserve dependency release times. Compare against bounded FIFO, bank round-robin and drain-first with identical cache. If common pages disappear under native batching, if response consumption dominates, or if a simple credit cap eliminates the gain, stop the specialized scheduler. An oracle that reorders unknown future requests is not realizability evidence.

## E — Stable base and mutable delta

**Scenario:** Billion-vector corpus, 0.1–1% daily insert/delete churn with bursts, 64 concurrent readers, visible updates within one second; immutable query-optimized base and bounded delta. Evaluate enough time to include complete rebuild and reclamation cycles.

**Coverage:** [FreshDiskANN](https://arxiv.org/abs/2105.09613) provides streaming graph maintenance. [SPFresh](https://arxiv.org/abs/2410.14452) offers an alternative through local partition rebalancing rather than recurring global rebuild. ZNS establishes host-aware append/reclamation as existing storage practice.

**Baseline family:** Buffered graph/delta merge with bounded streaming rebuild and epoch publication; separate SPFresh local-rebalance layout on a legal append/cleaning substrate. Include independent index merging plus physical cleaning before proposing coordinated fusion. Count duplicate generations, delta search work, journals, refresh, spare space and maintenance admission.

**Interface/classification:** Generic base/delta composition; K6–K9 make integration consequential, but ZNS/raw-flash hosts face related obligations. Runtime/index allocator or host mapping can own it. No a priori need for a general-purpose FTL.

**Discriminator/falsifier:** A promising residual is duplicate live-data movement when index consolidation and storage reclamation separately touch the same records. Demonstrate both on one trace, then compare joint copy with a baseline that already aligns lifetimes and reclamation units. Invalidate if ordinary immutable segments align the work, refresh cannot safely be combined, or maintenance debt merely moves beyond the measurement window.

## F — Fine logical updates through indirection

**Scenario:** Same quality target, 64 concurrent readers and bursty fine graph edge/vector updates; stable IDs, bounded publication latency, 20% physical spare capacity. Random logical modifications are serialized into legal physical allocation streams.

**Coverage:** [OdinANN §§3.2–3.5](https://www.usenix.org/system/files/fast26-guo.pdf) literally uses ID-to-location indirection, out-of-place records, update combining and concurrency control. Crucially, its GC-free claim concerns logical record reuse and explicitly targets FTL-backed SSDs; physical GC remains underneath. SPFresh is a separate partition-maintenance alternative, not a graph component to concatenate blindly.

**Baseline family:** OdinANN-like logical maintenance plus a legal append-and-clean translation layer; compare page-mapped, segment-mapped and locality-aware allocation variants, with equal metadata and spare space. Separate a base/delta competitor. Do not compare a legal proposal to an illegal in-place port.

**Interface/classification:** Conditional interface-specific adaptation under K6–K8, with a generic locality/reclamation tension. Reusing an invalid logical slot is not evidence of reusable physical flash space. Host allocator plus index indirection is realizable; a device FTL is only one implementation placement.

**Discriminator/falsifier:** Establish whether graph locality repair plus physical cleaning copies the same live records twice and whether stable-ID placement can eliminate a pass without raising lookup cost. Kill novelty if standard lifetime grouping and indirection recover the same frontier, or if map/cache misses and repair debt consume the savings. Enforce update visibility and snapshot semantics throughout.

## G — Admission, fairness and maintenance isolation

**Scenario:** Four tenants share fixed layouts and GPU; one issues long high-recall scans, two short interactive queries, one sustained updates. Aggregate concurrency 64–256; per-tenant recall and p99 commitments; refresh included.

**Coverage:** FlashFQ already treats heterogeneous flash request costs and fair throttled dispatch. Native cuVS search/batching is the GPU execution baseline. Combining storage admission, cache quotas and GPU scheduling is generic unless a measured cross-resource failure remains.

**Baseline family:** Weighted fair queueing plus per-tenant byte credits, bounded native GPU batching, cache quotas, and maintenance rate limits. Compare static channel partitioning against shared scheduling as alternative capacity allocations. Full-system admission must charge blocked responses and maintenance debt, not only submitted I/O counts.

**Interface/classification:** Generic open contention problem amplified conditionally by K3–K5,K9. Physical isolation cannot be inferred solely from a software tenant ID. Runtime policy can use known placement; device QoS support would be an explicit extension.

**Discriminator/falsifier:** Show a tenant meeting standalone targets but violating them under matched aggregate demand despite tuned simple quotas. A possible residual is simultaneous storage/GPU service imbalance. Invalidate a new scheduler if bounded batching and fair credits satisfy all targets, or if the apparent gain comes from rejecting more work or delaying maintenance indefinitely.

## H — Temporary hotspot replicas

**Scenario:** Immutable base, moving popularity hotspots persist minutes to hours, hot working set exceeds the allotted HBM cache, 128 concurrent readers; at most 5% extra flash capacity and an explicit copying budget. Optional updates require version-aware replica publication.

**Coverage:** [Scarlett](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/11/scarlett_eurosys11.pdf) already creates popularity-driven replicas within a storage budget; [C3](https://www.usenix.org/conference/nsdi15/technical-sessions/presentation/suresh) provides adaptive replica selection. These are generic distributed-system antecedents, not literal HBF implementations.

**Baseline family:** HBM caching plus stripe-balanced placement; static replicas plus load-aware selection; then lazy popularity-triggered replicas with hysteresis and copy throttling. Compare against moving data once. Charge all copies, obsolete versions, refresh, eventual reclamation and displacement of useful data.

**Interface/classification:** Generic replication composition with conditional K3,K6–K9 adaptation. Needs verified independent service locations, sufficient hotspot lifetime and legal free space. Host index/allocator can create alternate addresses; transparent device replication is not assumed.

**Discriminator/falsifier:** Test whether benefit over the hotspot lifetime exceeds creation, maintenance and retirement cost. Invalidate if HBM captures the hot set, copies share the bottleneck, popularity changes before amortization, or static replication/load balancing performs equally well. No benefit follows from skew alone.

## Independent judgment and limits

A–D are not made novel merely by naming HBF; their strongest residuals concern information timing, useful work per read, GPU regularity and legal request concurrency. E–H deserve interface-aware adaptation review, but none justifies selecting FTL as the contribution in advance. F has the clearest *porting incompatibility*, not automatically the clearest research novelty. B may yield a useful hardware/algorithm crossover explanation without a new mechanism. D is the cleanest fixed-layout diagnostic. These judgments prioritize discriminating evidence, not a winner.

Search scope: verified OCP sections above and primary sources for split-code search, partition/graph layouts, pipelining, dynamic ANN, ZNS, fairness and adaptive replication. This was not an exhaustive novelty search, implementation audit or product qualification. Product timings, queue limits, endurance and mapping behavior remain configuration-specific; no synthesized FLINT/OCP device was used. All residuals and falsifiers are reviewer proposals.
