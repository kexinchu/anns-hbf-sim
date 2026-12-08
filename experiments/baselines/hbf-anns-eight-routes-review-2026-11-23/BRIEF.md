# Eight HBF–ANNS routes: independent review brief

Date: 2026-11-23. Author-authorized internal research design review; not a venue review or an experimental validation. Do not run GPU/storage experiments. Use public primary literature and OCP HBF spec, distinguish published mechanisms from proposals and evidence gaps. Do not transmit local unpublished material to external search engines. Search with generic technical terms and public paper names.

User asks multiple independent agents to review all eight routes, identify existing-method compositions vs HBF-specific tensions, give a concrete scenario and strongest compatible baseline for every route, without converging on FTL first.

Neutral route definitions:
- A: progressive precision acquisition: coarse routing/representation in HBM, independently readable finer representations in HBF, choose which candidates need more information.
- B: coarser pruning plus regular partition scans: read more data to reduce sparse gathers, candidate generation, small kernels and sequential search decisions.
- C: layout around search progress: a read returns adjacency, compact neighbor information and bounded local topology, potentially with replicas, to reduce dependent read rounds.
- D: keep index/layout mostly fixed; schedule already-ready work across queries, merge legal common reads, bound in-flight work and GPU consumption.
- E: stable query-optimized base plus mutable delta; coordinate index merge/rebuild, physical placement, version publication and reclamation.
- F: fine-grained logical updates through stable IDs and indirection; out-of-place physical writes; restore locality and reclaim old versions in background.
- G: stable physical layout; resource admission, fairness, query/maintenance isolation, HBM cache and GPU scheduling for multiple tenants.
- H: temporary replicas or alternate placements for persistent hotspots; route reads among legal copies and retire copies safely with capacity/write/reclamation costs.

For EACH route provide:
1. Concrete scenario (index/data/query/update/concurrency/resource/quality regime), explicitly a proposed workload not a measured result.
2. Closest existing works with verified primary links and exactly which mechanisms overlap. Distinguish literal prior coverage from compatible combination or new adaptation.
3. Classification: generic composition, generic open tension amplified by HBF, conditional HBF interface-specific tension, or presently unsupported. These are not mutually exclusive at different abstraction levels.
4. Exact HBF assumption; whether NAND/SSD has the same issue; host-observable/control boundary; no mixed device configurations or assumed bank-buffer leases.
5. Strongest compatible baseline family: concrete compositions with matching semantics/quality and all capacity, HBM, replication, metadata, buffers, maintenance and latency budgets. Mutually exclusive index/layout choices are separate baselines, not one impossible super-baseline. Same mechanism baseline on same HBF model vs deployment baseline on GPU+SSD must be separated.
6. Potential residual, discriminating counterexample/experiment, and invalidation condition. Do not claim absence of novelty from shallow search or HBF benefit from measured SSD/GPU numbers.
7. Could mechanism live in index/runtime/host mapping/device? Do not choose FTL a priori.

Independence protocol: no reading other reviewers' files until root explicitly starts cross-review. Write your own report, include search scope/limits, and send concise conclusion. A second round will expose disagreements, not take a majority vote as truth.

Known source anchors to verify, not mandatory conclusions:
- OCP HBF v0.7.0 https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/
- SPANN https://www.microsoft.com/en-us/research/publication/spann-highly-efficient-billion-scale-approximate-nearest-neighbor-search/
- SPFresh https://arxiv.org/abs/2410.14452
- OdinANN https://www.usenix.org/system/files/fast26-guo.pdf
- cuVS CAGRA https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/cagra
- ZNS https://www.usenix.org/conference/atc21/presentation/bjorling

Write outputs only in this review directory; do not modify earlier experiment artifacts or other reviewers' reports.
