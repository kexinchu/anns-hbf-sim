# Independent systems baseline review of eight HBF–ANNS routes

2026-11-23. All scenarios below are proposed tests, not measurements. No experiments were run, and no other review was read. This review uses public primary sources; it makes no claim that a literature search proves absence of novelty.

## Shared rules and interface boundary

Use one actual HBF configuration, with its bandwidth, capacity, sensing/programming times, topology and optional features recorded together. Do not construct a device from unrelated favorable parameters. The reviewed [OCP HBF v0.7.0 specification](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/) says:

- §5.3: 64-byte requests; bank-local sense ordering; at least two page buffers per bank; full-page consumption before a third page is recommended. Batch hints affect scheduling; they are not reservations.
- §5.4: core writes assemble complete 4 KiB pages, obey sequential local-address constraints, and complete after programming. This is not arbitrary byte overwrite.
- §11.4: wear leveling can be vendor/base-die or host controlled; the device does not relocate live data or perform GC. Remapping requires invalid data and no further reads to the zones.
- §11.5: refresh obligations and thresholds are product dependent.

These are interface statements, not measured performance. No route may assume a host-visible cache-residency query, cache-buffer lease, arbitrary physical-page placement, preemptible sensing/programming, or free copying. A design needs an explicit host-address/topology mapping and synchronization contract before exploiting physical independence. Product-specific scratchpad is a separate optional resource, never free HBM.

Common proposed workload: 100M 768-dimensional embedding vectors, cosine via normalized L2, top-10, recall at least 0.95, 32 GiB HBM total, a single GPU, corpus exceeding HBM. Total allocated HBF capacity is capped and includes every representation, adjacency, replica, free reserve and retired version. Report CPU DRAM separately. Unless varied below, use identical held-out queries and initial cache state, sweep concurrency 1–128, and compare sustainable arrival rate under the same end-to-end p99 SLO. These numbers select a test regime; they do not establish feasibility or a device result.

**Two necessary evidence levels.** Fixed-trace execution holds candidate requests, dependencies, IDs, versions, distances and outputs fixed: useful for isolating scheduling or address placement. Only ready work may issue; a trace must not reveal future graph edges. Closed-loop same-quality execution reruns candidate generation, stopping, graph traversal and reranking with the intervention active. A/B/C require this; E/F require time-varying ground truth; D/G/H still require it when completion order changes search. Fixed-trace savings alone cannot establish whole-system ANN benefit.

Each route needs (1) a mechanism control on the same HBF model/device and (2) a separate deployment comparison with tuned GPU+SSD/CPU+SSD. Hardware cost, power and capacity are deployment axes, not quietly assumed equal. Competing index families remain separate configurations. Named papers below are literal existing mechanisms in their published environments; compositions with GPU kernels, HBF placement, new consistency wrappers or different schedulers are proposed baseline ports, not claimed existing implementations. Their compatibility and implementation costs must be demonstrated. Every configuration budgets compression metadata, routing, queues, scratch, top-k buffers, cache, pinned staging, old versions, update logs and maintenance work; use peak, not average memory. Tune all on training queries, then freeze policies for held-out testing.

## A — Progressive precision acquisition

**Scenario.** Read-mostly corpus, concurrency 1–32, heterogeneous query difficulty; HBM holds coarse codes/routing while separately addressable fine codes reside in HBF. Sweep recall 0.95–0.99 and code precision. Easy queries should terminate before fine reads; hard queries must retain quality.

**Overlap/baselines.** [Extended RaBitQ](https://arxiv.org/abs/2409.09913) supports arbitrary compression rates; [GPU IVF-RaBitQ](https://arxiv.org/abs/2602.23999) provides GPU-native low-bit encoding, distance computation and fused search, including reported regimes avoiding raw reranking. [FusionANNS](https://arxiv.org/abs/2409.16576) already combines tiers, heuristic reranking and redundant-I/O elimination. None establishes that any bit prefix of any code is independently meaningful. Compare separate families: tuned IVF-RaBitQ precision/probes without rerank; IVF-PQ with bounded exact rerank; compressed CAGRA with rerank where useful. Within each eligible family add page grouping, cache and asynchronous bounded pipelines. Compare fixed coarse-plus-rerank against adaptive refinement, and separately optimize HBM allocation between richer codes and cache.

**Assessment/boundary.** Generic composition; conditional interface-specific tension if independently useful refinements produce avoidable sensing despite cheap host transfer. NAND SSD has the same coarse-read problem. Host can choose representations and request order; physical independence needs verification. Index/runtime implementation is sufficient initially.

**Residual/test/kill.** Two equal-recall alternatives can reverse rank when fine-read service slows: richer HBM codes reduce cold reads but cost GPU work; coarse codes do the opposite. Sweep a calibrated service model with legal dependencies, count full senses and GPU selection/decode cost, then closed-loop held-out queries. Kill the refinement mechanism if savings disappear after page aggregation, stronger fixed precision, or equal-information stopping; retain a measured crossover explanation if one survives. An oracle with true distances unavailable to the baseline is only an upper bound.

## B — Coarser pruning and regular partition scans

**Scenario.** Same corpus, concurrency 32–128, broad semantic queries; compare scattered graph candidates with balanced list scans under recall 0.95. Permit extra vector examinations and bytes in exchange for fewer dependent decisions.

**Overlap/baselines.** [SPANN](https://www.microsoft.com/en-us/research/publication/spann-highly-efficient-billion-scale-approximate-nearest-neighbor-search/) already uses balanced posting lists, closure augmentation and query-aware list pruning. [RUMMY](https://www.usenix.org/system/files/nsdi24-zhang-zili-pipelining.pdf) combines shared-list transfer elimination, GPU utilization improvements and reordered pipelines. GPU IVF-RaBitQ supplies a fused compressed-scan baseline. Compare SPANN-style routing plus batched compressed scans and optional rerank; tuned native IVF-PQ/RaBitQ; and compressed [CAGRA](https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/cagra) as an independent graph family. Do not force graph search to emulate IVF or attach incompatible routing schemes.

**Assessment/boundary.** Generic algorithm/hardware tradeoff, potentially amplified by HBF. Required assumption: useful flash service is cheap relative to dependent control and GPU irregularity. High link bandwidth alone is insufficient; SSD arrays can exhibit the same crossover. Index and GPU runtime own most decisions.

**Residual/test/kill.** Search for a real workload where weaker pruning increases bytes but reduces measured completion time after fused kernels, batching and pipelining are tuned. Require matched recall and p99, not equal probe count. Partition size and replication are charged. Kill an HBF-specific claim if the improvement tracks ordinary batching or persists unchanged across SSD/HBF service regimes; that can still support a generic execution study. A fixed list trace tests execution, not whether coarser pruning is beneficial.

## C — Layout around search progress

**Scenario.** Graph corpus, concurrency 1–8, high recall 0.99, cold tail queries whose next expansion depends on fetched adjacency. Store compact neighbors and bounded local topology with an expansion record; cap replication at, for example, 10% of total index bytes.

**Overlap/baselines.** [Starling](https://arxiv.org/abs/2401.02116) already combines an in-memory navigation graph, locality-oriented disk reordering and block search. Graph records containing vectors and adjacency are also explicit in [OdinANN](https://www.usenix.org/system/files/fast26-guo.pdf). Compare Starling-style block expansion plus compressed distances, beam lookahead, async reads and trained hot-node caching; a no-replica reordered graph; and a graph retaining more topology/codes in HBM. A separate SPANN/IVF configuration challenges whether graph dependency should exist at all.

**Assessment/boundary.** Generic open layout tension, conditional HBF adaptation. Need evidence that one fetched unit contains useful *future* search work without extra serialized sensing. SSD block layouts face the same problem. Host/index controls packing and replica metadata; device changes need an independently demonstrated interface limitation.

**Residual/test/kill.** Construct a held-out distribution where one local block supplies two successive legal expansions while a conventional block contains irrelevant neighbors. Compare under identical total bytes, including replicas and cache opportunity cost; count dependency rounds, not just page count. Evaluate misses and changed search paths closed-loop. Kill if node reordering/block search captures the benefit, if prefetched topology is rarely useful, or if replication reduces cache so enough new misses offset shorter paths. A layout selected using test-query future paths is an oracle, not a design.

## D — Scheduling already-ready work

**Scenario.** Fixed IVF layout, bursty concurrent arrivals 8–128, overlapping probed lists, limited HBM staging; query deadlines preclude waiting for arbitrarily large batches. Also test low-overlap graph-frontier traces.

**Overlap/baselines.** RUMMY directly covers cross-query transfer reuse, grouping and transfer/compute reordering; FusionANNS covers redundant-aware I/O deduplication. Native cuVS batch/concurrency tuning is mandatory. Compare native batches; tuned admission/byte limits plus double buffering; and RUMMY-style list-sharing plus deadline-aware flushing. Exact shared reads require the same data version and authorization semantics. GPU work remains query-specific unless algebraically shareable.

**Assessment/boundary.** Generic composition unless residual depends on an exposed HBF ordering/cache constraint. Required assumption: ready-work diversity across independent resources survives existing scheduling. Ordinary SSD queues and GPU pipelines have the same generic issue. Host runtime owns admission/coalescing; device scheduling is an optional experiment, not the starting point.

**Residual/test/kill.** Minimal test: ready requests to several resources, where reuse-oriented order strands an independent GPU stage but service-aware order finishes it without delaying deadlines. First preserve the entire dependency DAG and output; compare all simple policies plus a clairvoyant bound charged for buffers. Then rerun closed-loop arrivals. Kill if static concurrency/byte caps and ordinary pipelining absorb the benefit, or if overlap appears only under forced serial execution. Charge batching delay, cancellation waste and fairness, not only service throughput.

## E — Stable base with mutable delta

**Scenario.** Base corpus receives 1% daily replacements/deletes with concentrated distribution drift; queries must see updates within one second. HBM delta has a hard limit; evaluate multiple merge cycles at steady-state occupancy, concurrency 32, recall 0.95 on each published version.

**Overlap/baselines.** [FreshDiskANN](https://arxiv.org/abs/2105.09613) is a direct streaming graph-maintenance baseline. [SPFresh](https://arxiv.org/abs/2410.14452) counters global rebuild using local partition splits and boundary reassignment. [ZNS](https://www.usenix.org/system/files/atc21-bjorling.pdf) already connects sequential writes, lifetime grouping and host reclamation. Compare base/delta with incremental merge and lifetime-aware placement; SPFresh-style local updates as a separate partition index; OdinANN-style direct insert as a separate graph index, enforcing identical visible-update semantics.

**Assessment/boundary.** Generic composition with conditional interface-specific publication/reclamation constraints. Needs host allocation and safe retired-version tracking under the shared write contract. SSD/ZNS has closely related constraints. Index maintenance plus host allocator is the first implementation boundary.

**Residual/test/kill.** Test whether aligning merge output lifetimes and publication epochs eliminates relocation that an independently optimized merge and allocator cannot avoid within the same reserve. Include fresh queries to delta, GPU neighbor search, copy traffic, old-generation pinning and refresh. Counterexample must contain a complete update/query schedule and bounded reserve, not unrelated fragments. Kill if local maintenance avoids global merging, or a standard lifetime-aware allocator plus epoch reclamation matches performance. Correct publication alone is necessary engineering, not novelty.

## F — Fine logical updates, indirection and background locality repair

**Scenario.** Graph index, small adjacency changes spread across hot and cold nodes; insert/delete bursts at 0.1–1% corpus/day. Stable IDs, per-record atomic publication, strict deletion visibility after acknowledgment, bounded version retention and concurrency 32. Do not require or claim a whole-graph snapshot. If stronger operation-level snapshots are the application contract, both proposal and baseline must implement and pay for them; OdinANN cannot silently supply that stronger contract.

**Overlap/baselines.** OdinANN already combines out-of-place fixed-record updates and per-record concurrency, with spare slots and a default doubled disk allocation. Its GC-free claim concerns its record-management scheme; it cannot be imported as proof that raw HBF needs no erase/reclamation. FreshDiskANN and [IP-DiskANN](https://arxiv.org/abs/2502.13826) provide alternative maintenance algorithms; ZNS supplies the generic host-managed append/reclaim baseline. Test the chosen graph algorithm over a log-structured host mapper, size-class records and lifetime-separated segments; compare OdinANN separately at matched reserve and semantics.

**Assessment/boundary.** Indirection is generic; a legal HBF update path is conditionally specific. Requires complete new physical writes and safe mapping publication, not physical in-place mutation. NAND/SSD shares erase constraints; conventional SSD hides some work. Index or host mapping can implement it; an FTL is one placement, not a contribution by itself.

**Residual/test/kill.** A candidate residual is adjacency locality decaying faster than reclamation can restore it under a fixed copy budget. Track mapping misses, search rounds, update acknowledgments, write amplification and long-lived readers across steady state. Kill if batching, reserved slots or normal segment cleaning resolves the tension, or if benefits require weaker consistency than the baseline. Fixed-trace update replay cannot validate evolving graph recall.

## G — Multi-tenant resource isolation

**Scenario.** Four tenants: latency-sensitive low-rate search, high-throughput scan, skewed graph search and continuous maintenance; fixed placement, per-tenant recall 0.95 and distinct declared p99 SLOs. Same 32 GiB HBM includes all tenant caches and queues.

**Overlap/baselines.** [Pisces](https://www.usenix.org/conference/osdi12/technical-sessions/presentation/shue) combines weighted fair queuing, placement and replica selection for multi-tenant storage. [FlashShare](https://www.usenix.org/conference/osdi18/presentation/zhang) coordinates application attributes, scheduling and cache allocation across storage layers. [FlashBlox](https://www.usenix.org/conference/fast17/technical-sessions/presentation/huang) addresses isolation versus wear with dedicated flash resources. These establish generic coverage, not an ANN/HBF solution.

Compare fixed per-tenant reservations, weighted service accounting plus admission, cache partitions with borrowing, maintenance tokens, and GPU time/buffer controls. Under stable placement, do not award this route FlashBlox-style relocation for free. Include native GPU partitioning where supported as a separate capacity/performance configuration.

**Assessment/boundary.** Generic open multi-resource tension, conditionally amplified by HBF. Needs measurable interference and controllable admission; hard physical isolation additionally needs verified resource mapping. SSD already exhibits this. Runtime is sufficient for first tests; absent preemption limits the guarantee.

**Residual/test/kill.** Use an explicit workload where equal-byte fairness misallocates bank service or GPU work, then compare cost-aware weighted queues and conservative reservations. Measure per-tenant slowdown/SLO misses, admitted demand, rejected work and maintenance debt. Kill if ordinary cost-aware admission suffices, or “fairness” improves only because work is silently dropped or maintenance is postponed indefinitely. Fixed traces establish resource fairness; closed-loop tests verify utility and quality.

## H — Temporary replicas for persistent hotspots

**Scenario.** Read-mostly hot set larger than remaining HBM cache, sustained hotspot lasting minutes, concentrated service on a subset of resources; spare HBF reserve fixed at 10%. Shift the hotspot and include a low-rate update stream.

**Overlap/baselines.** Pisces already includes placement and replica selection under changing skew. SPANN's posting-list augmentation is search-oriented replication, a different purpose but a competing capacity allocation. Compare no copies plus admission; adaptive HBM caching; static striping; one-time migration; ordinary dynamically created mirrors with threshold-triggered placement and least-loaded legal-copy routing; and the proposed specialized temporary-copy policy. Generic dynamic mirroring is the direct same-mechanism control, not merely a cache comparison. Hold HBM and HBF capacities separately fixed: HBF bytes do not automatically buy HBM bytes. Also compare using reserve for richer representations, layout expansion, or fewer GC stalls.

**Assessment/boundary.** Generic placement/replication tension; conditional HBF specificity requires host-controlled copies reaching demonstrably independent service resources. NAND/SSD has the same load-balancing problem. No mapping visibility means the bank-level claim is unsupported. Host mapper and runtime suffice if placement is exposed.

**Residual/test/kill.** Require cumulative saved query service over hotspot lifetime to exceed detection, copying, update propagation, refresh and reclamation costs, including tail interference. Sweep hot-set size, lifetime and phase-change rate. A useful counterexample is persistent skew exceeding cache capacity with idle independent resources; a single permanently hot page fitting in cache is a weak case. Validate versions and safe retirement. Kill if HBM caching or migration matches the gain, copying cannot be amortized, or spare capacity alone explains the result. Count reads and maintenance closed-loop; trace replay gives only a placement bound.

## Review judgment and search limits

A–D already have strong literal mechanism overlap; E–H have substantial storage-system overlap and especially easy-to-miss semantic/resource mismatches. None is established as novel or beneficial by the route label. The best next artifact is a small complete counterexample per surviving route against its strongest *compatible* family, with a legal interface and an equal-budget frontier. No basis here selects FTL first, or eliminates non-FTL mechanisms.

Search covered the listed primary papers, current cuVS CAGRA documentation and HBF v0.7 sections; it was not a systematic survey of all 2025–2026 ANN, GPU scheduling or flash-management work. Public performance numbers were not imported as HBF predictions. Memory was consulted only for the prior methodological caution about matched software baselines; no earlier local result was used as evidence (MEMORY.md:305–325).
