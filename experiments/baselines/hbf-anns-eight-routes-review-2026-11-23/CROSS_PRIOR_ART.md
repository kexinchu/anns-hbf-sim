# Cross-review: consequential corrections and decisions

2026-11-23. Read REVIEW_BASELINES.md and REVIEW_HARDWARE.md only after saving my first-round report. This addendum preserves that report. No experiments performed. Four disagreements concern the strength and meaning of prior coverage, not votes about which route wins.

## 1. A/C need their closest information-placement mechanisms

The baseline review's A list is incomplete without **literal RaBitQ-SSD**, rather than only Extended RaBitQ, GPU variants and FusionANNS. The split-prefix representation and bound-driven selective external access directly match A. A richer fixed quantizer is necessary but cannot substitute for the same-mechanism competitor. Preserve native extra-precision-code reranking when appropriate; do not force every RaBitQ-SSD baseline to fetch raw vectors or perform exact reranking unless the requested output semantics require it. [RaBitQ-SSD paper](https://arxiv.org/abs/2610.02652), [author implementation](https://github.com/VectorDB-NTU/RaBitQ-SSD)

For C, Starling is necessary but insufficient. **AiSAQ explicitly puts out-neighbor PQ vectors inside the current node's storage chunk**, enabling next-hop distance decisions from that chunk. This is closer to C's adjacency-plus-compact-neighbor proposal than merely packing related graph records together. Its original implementation did not support filtering/dynamic indexing, so those features cannot be silently inherited. [AiSAQ §3](https://arxiv.org/html/2404.06004v1)

**Decision:** C's baseline family must contain native AiSAQ, native PipeANN, and a separately identified AiSAQ-style record plus PipeANN-style pipeline adaptation, alongside page-search layouts. The last combination is not established by naming two papers: verify candidate visibility, PQ availability, buffer ownership and stopping semantics. [PipeANN](https://www.usenix.org/conference/osdi25/presentation/guo) removes strict compute/I/O sequencing; it does not prove compatibility with arbitrary replicated multi-hop records. A residual must survive both richer fetched information and stronger asynchronous search. This narrows mechanism novelty while leaving the locality-versus-dependent-round tension open.

## 2. D's physical-resource scheduling has stronger architectural antecedents

All three first-round reports underemphasized **NDSearch**. Its LUNCSR stores physical allocation information; its allocator groups queries/candidates by LUN and plane to reuse fetched pages. It also predicts selected second-order neighbors for speculative search. These are direct antecedents to physical-resource-aware cross-query grouping and overlap. NDSearch uses modified near-data-processing hardware and evaluates a simulated SSD component, with large batched traces; it is not an executable host-only HBF baseline. [NDSearch §§IV, VI, VII](https://arxiv.org/html/2312.03141v2)

**Decision:** Separate two questions. For novelty, “ANNS-aware scheduling by flash resource” and “merge common page work across queries” are already covered mechanisms. For evaluation, build a same-HBF ready-only counterpart using only exposed mapping, with equal queue/buffer budgets. Evaluate speculation separately, charging unnecessary reads/computation and bounded cancellation. NDSearch's published platform must not be assigned to a host-only competitor without hardware cost.

The narrow D hypothesis survives only if actual HBF ordering/buffer constraints plus GPU response consumption create a residual beyond mapped grouping, ready-only deduplication and calibrated credits. The hardware review's proposed simple bank-drain controls are valuable discriminators. Absence of application buffer leases restricts implementation; it does not erase the earlier architectural mechanism.

## 3. F's porting incompatibility is real, but does not establish new update machinery

Both reviews correctly distinguish OdinANN's logical reuse from physical reclamation. Tighten the same point into an executable contract: an invalid logical slot cannot be overwritten as a fresh raw-flash allocation; the baseline needs a legal allocator/cleaner and all of its traffic. OdinANN gives consistent records, explicitly not an atomic whole-graph snapshot. Its default spare-slot configuration doubles logical disk allocation; a scenario with only 20% reserve cannot silently retain that configuration. Retune and report feasibility or retain it as an infeasible reference. [OdinANN §§3.2–3.3](https://www.usenix.org/system/files/fast26-guo.pdf)

The material missing competitor is **LSM-Vec v3**, whose architecture separates graph and vector data, absorbs edge changes out of place, and uses vector reordering. That directly challenges claims that adjacency/payload separation and locality restoration are new components. [LSM-Vec v3](https://arxiv.org/abs/2505.17152v3)

**Decision:** Evaluate at least two independent families: OdinANN-style fixed-record maintenance over legal HBF allocation, and decoupled graph/vector maintenance. A proposed integrated policy must beat normal lifetime grouping/cleaning without changing visibility guarantees. Hardware compliance is necessary engineering; a research residual would be an unavoidable conflict between read locality and legal write/reclaim formation at matched reserve. This does not privilege F over A–D or select firmware as its implementation layer.

## 4. H needs MOST, but MOST does not settle intra-HBF placement

The hardware review cites older distributed replication; the baseline review includes dynamic mirrors but leaves their nearest named mechanism implicit. **MOST** is a directly relevant modern storage baseline for limited hot-data mirroring and flexible read routing, reducing the scope of novelty in “temporary replicas rather than migration.” [MOST, FAST 2026](https://www.usenix.org/conference/fast26/presentation/tu)

**Decision:** Retain MOST-style mirroring as a policy adaptation, not a claim that MOST implements bank-aware HBF copies. Intra-HBF independence, write formation, versions and eventual physical reclamation remain to be proved. Hold HBM and HBF capacities separately fixed: extra flash capacity does not automatically buy cache capacity. Compare a cache allocation only when its memory budget is explicitly available. Persistent skew exceeding cache size is necessary, not sufficient; replication must outperform striping, migration and generic mirroring after complete lifecycle costs.

B/E/G classifications stand, subject to these stronger neighboring mechanisms. None of these corrections proves every conditional residual absent. They change the baseline obligations and narrow what a future claim can legitimately call new.
