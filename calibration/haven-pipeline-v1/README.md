# Explicit finite stage resources (uncalibrated)

This increment models candidate/query ingress, an external media-readiness boundary, distance computation, bounded multi-pass selection, and result egress. It is a parameter scheduler, not HDL, gem5, an OCP NSP protocol, or a reproduced HAVEN implementation. No fitting or performance experiment is enabled.

## Frozen semantics of this version

- Each query takes one queue slot, and its candidate count must fit the configurable per-slot entry capacity. Oversized queries are rejected rather than silently spilling. Admission is FIFO by `(arrival,id)`.
- A slot remains owned through media wait, computation, selection and result egress. Release precedes admission at equal timestamps. This is a conservative explicit policy, not a recovered paper rule.
- One shared distance engine, one shared sorter and one shared half-duplex ingress/egress link. Resource arbitration uses `(ready_time,id)`; already executing stages are nonpreemptive. Replication and full-duplex alternatives are not yet modeled.
- Ingress bytes = `4*(candidate_count + dimensions)`; egress = `8*k`. These specify 32-bit query elements/IDs and assumed 32-bit returned scores. Storage vector dtype may differ. Actual distances retain the existing Python functional precision: this is NOT a validated wire encoding or hardware arithmetic format.
- MAC duration = `n*ceil(dim/lanes)*dimension_group_ticks`. This explicitly lumps subtract/square/accumulate costs into a supplied parameter. Sort duration = `passes*sort_pass_ticks`. Neither parameter has a calibrated default: every `Resources` instance must supply it.
- Media readiness comes from the prior EventLab loop, rounded up to whole fixture ticks. Compute waits for both ingress and media readiness. Media requests have already run and are NOT delayed by slot admission. Therefore this is a replay composition, not an online shared-media/NSP contention model. It cannot support end-to-end QPS claims.

The integrated fixture uses two slots, 1024 entries/slot, 128 bytes/tick, 32 lanes, one tick/dimension-group and 36 ticks/sort pass, with 1000 ps/tick. Those numbers are synthetic test inputs, not a HAVEN timing calibration. The functional result is the already independently checked exact top-k, associated with the modeled completion; payload values do not traverse this scheduling model.

## Validation

150 deterministic randomized schedules are compared record-for-record against an independently coded integer-tick reference (the production model jumps between events). A separate resource trace auditor checks slot capacity, exclusive use, matching completion times and complete reclamation. Three hand calculations check immediate single-query completion, one-slot backpressure, and delayed media readiness. Sixteen negative tests cover malformed capacities/jobs and corrupted resource timestamps. These do not prove all possible policies or error recovery.

Both the small and 1024-candidate loops use real EventLab page completions for three vector layouts. They retain independent byte mapping and top-k checks; `pipeline.json` records every modeled resource stage, explicit parameters, media readiness and returned result. No failure/reset behavior or concurrent media backpressure is claimed for this new scheduler.

Remaining required work: online media request issuance tied to finite queue admission; feedback from resource availability; realistic finite payload/frame storage; cancellation/reset through all stages; data precision and resource replication sensitivity; separately frozen fit/holdout calibration. Performance remains closed.
