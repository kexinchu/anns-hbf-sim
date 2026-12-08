# Comparison contract for the eight-route review

Status: proposed evaluation contract, not an executed experiment. 2026-11-23.

## Questions kept separate

1. Does an existing method literally cover the proposed mechanism?
2. Is the route a feasible combination/adaptation of existing mechanisms?
3. Is there an unresolved interaction after the compatible combination is tuned?
4. Does that interaction require HBF interface semantics, or does HBF only change relative costs?
5. Would the deployment beat GPU plus SSD under an explicit resource/cost envelope?

A yes to (4) is neither necessary nor sufficient for a publishable system. A familiar mechanism does not disprove an informative system result; a new interface alone does not prove novelty. No review vote validates a performance claim.

## Two baseline levels

- Mechanism controls: same HBF configuration and legal interface, same index/precision when isolating execution, tuned ordinary placement/mapping, best legal caching/prefetching/read grouping and GPU consumer. This establishes added value beyond porting to faster storage.
- Deployment alternatives: GPU-native compressed resident search when feasible; GPU plus tuned SSD paths; host-DRAM alternatives only when the budget admits them. Device count, capacity, memory, maintenance and power/cost must be accounted explicitly; absent HBF product costs, report a parameter frontier rather than invented cost efficiency.

Mutually exclusive graph/IVF layouts and precision formats form separate branches. A baseline family is an envelope of executable configurations, not a hypothetical union of incompatible systems. A proposed GPU port of a CPU algorithm is an adaptation to implement and validate, not a measured official implementation.

## Fixed versus adaptive traces

- Fixed trace/outputs: isolate mapping, read execution, buffering, scheduling and kernels. Preserve dependency release times or reproduce the actual producer; future request knowledge is not free.
- Closed-loop search: required when precision, graph topology, search breadth, early stopping or traversal order changes. Match queries, recall target, returned-result semantics, update visibility and resource budgets, not identical address traces.
- Online service: include arrival queueing, request grouping delay, complete drain, p50/p99, query mix and maintenance debt. Do not infer steady-state benefit from a finite interval that leaves writes/reclamation pending.
- Dynamic data: explicitly choose consistency (record-consistent versus graph-wide snapshot), acknowledged write durability, deletion semantics, freshness and crash/recovery guarantees. ANN approximation does not relax storage correctness automatically.

## Resource ledger

Separate HBM, host DRAM, pinned staging, bank buffers and optional scratchpad. Count index codes/graphs, mapping metadata, duplicated payloads, in-flight requests, full-page staging, selection workspaces, versions, delta/WAL, free blocks and migration scratch. Report capacity and write/erase amplification separately. Extra HBF bytes do not buy equal HBM bytes for free: compare identical budget vectors or a clearly stated cost frontier.

## Required counterfactuals for HBF specificity

All are hypothetical controls until implemented; nonphysical controls are labeled oracle bounds.

1. Same legal interface and HBF organization, but ordinary versus proposed policy. Re-tune both.
2. Change external delivery bandwidth while keeping core sense service and mapping fixed; then vary core service independently. Do not make all latencies scale with bandwidth.
3. Replace partial reads by complete-page staging into an equal-budget software cache; include transfer, cache admission and eviction costs.
4. Compare generic bank-aware request grouping/age control where the exposed mapping allows it; do not give the candidate private bank-state knowledge while withholding it from its baseline.
5. Evaluate realistic bank/address mapping and workload skew against simple striping/hash placement, plus held-out layouts. Capacity balance does not imply simultaneous-access balance.
6. Compare maintenance-aware ordinary allocators with proposed semantic grouping under matched freshness and safe retirement. Charge active copying; remapping is not free data migration.
7. For temporary replicas, compare no replication, static equal-capacity replication, dynamic cache/tiering and ordinary online mirroring; include creation, adaptation lag, invalidation and eventual physical reclamation.

An effect also appearing on NAND/SSD is not HBF-exclusive. A reversal of the best policy across calibrated device regimes can still be a valid HBF-relevant result, but needs an explanation beyond changing a bandwidth constant.

## Evidence limits

This review performs literature and interface analysis only. Existing local GPU results establish configuration-specific software alternatives, not HBF bottlenecks. No new GPU, NVMe or physical HBF measurements are part of this review. A concrete scenario is a workload proposal; a residual is a hypothesis until tested against the executable baseline envelope.
