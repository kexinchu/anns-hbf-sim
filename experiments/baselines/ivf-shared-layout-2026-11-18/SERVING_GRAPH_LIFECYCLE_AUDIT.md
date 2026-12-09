# Serving-cost audit: query graphs and normal entrypoint

**Finding:** current custom graph replay is a valid warm producer phase measurement, not demonstrated latency for an unseen query entering a reusable server. Treating it as that latency would grant free query-specific graph construction or an unimplemented graph cache. This audit is source-only; no experiment, GPU context or optimization was launched.

## Observed timing boundaries

|Path|Included in reported interval|Outside the interval|
|---|---|---|
|Adaptive custom whole-query graph|Graph launch/completion; pinned-input H2D, device metadata/LUT, ADC, selection and captured tile operations|CPU coarse routing and pinned packing; capacity policy; allocation/free; warm execution; capture/graph creation; candidate export and downstream controller|
|Original V6 graph|Pinned-input H2D, metadata/LUT, ADC and radix selection after a separate cache flush|Coarse routing; most workspace allocation; warm execution and graph creation; flush itself; candidate export/raw refinement. A limited host packing interval is reported separately|
|Native cuVS ordinary interface|Normal Python/API dispatch within run, setup/H2D/LUT, ADC, selection and tile-ID merge; CUDA and launch-to-completion wall intervals|Coarse routing/prepare, workspace and resource construction, warm validation, candidate export/checks/raw refinement|
|Native SAME2000 custom quality runner|Correct actual candidate generation and exact CPU raw quality|No normal serving latency claim; it creates a per-query graph and replays it for correctness|

Event timings and launch-to-completion wall clocks remain useful diagnostics when labeled at those boundaries. Warm graph timings are not fabricated, but adding modeled raw service to them does not close the missing serving costs. Conversely, a naive capture-per-request implementation is not automatically the strongest achievable baseline: ordinary launches or reusable graphs may avoid that cost.

## Why the current graphs are query-shape-specific

`FullPlan` captures n, nblocks, k and the allocated score/selector pointers. `TilePlan` also captures the Python-unrolled tile count, offsets, each merge's n/nb and the final partial-tile count. `ResidentProducer.prepare` updates pinned cell IDs/query values and host dimensions, but replaying a previously captured graph does not update its captured scalar arguments or topology. The current driver explicitly releases and recreates graphs/scratch between queries; sequence equality therefore does not demonstrate reusable unseen-query graphs.

V6 instead retains separate graphs, per-query inputs and scratch for a small known query set. Its repeated sequence checks prove pointer ownership and correctness for those retained graphs. The256MiB flush changes data-cache conditions; it does not measure graph construction or an unseen-query graph-cache miss. Those retained memory footprints cannot be extrapolated to a cache of arbitrary queries beside8GB codes.

## Minimal realistic reference before an E2E claim

First use ordinary launches for both custom and cuVS, with one explicitly single-flight persistent corpus/metadata/book/input owner and bounded reusable scratch/output/raw staging. After the common coarse-route-ready point, include updating host dimensions, filling pinned inputs, selecting the legal full/tiled path, setup/LUT/ADC/selection launches and all mandatory control. Export selected IDs or addresses to the actual controller destination before stopping the controller-ready wall clock. A device-resident controller may avoid host export only if implemented and charged comparably.

The query N and tail counts must be passed dynamically within preallocated capacities. Output buffers and cuVS resources should be retained when supported. Any required allocation, resize, eviction or resource rebuild belongs in the per-query wall time; a steady-state path that avoids them must be demonstrated, not assumed. Do not allocate independent maximum full and tiled workspaces without charging both; lifetime-exclusive reuse can be designed and verified. Multiple active queries require additional workspace/queue accounting beyond the single-flight reference.

Measure the custom ordinary dispatch and cuVS ordinary dispatch with the same entrypoint and cache context. Keep the existing graph replay as a separate optimized-kernel-path diagnostic. This finite control is sufficient to establish whether graph lifecycle changes the current comparison before implementing a graph optimization.

A later reusable graph alternative may use a small, explicitly budgeted shape-bucket set or measured graph-parameter updates. It needs stable owned addresses, device-visible actual counts, safe grid guards, correct infinity padding and tail merges, and a bounded node count. The current FULL kernel cannot simply launch padded extra blocks: its route lookup assumes every block belongs to one of317 cells. An unchanged maximum-shape graph is therefore not an already available safe optimization. Include bucket construction/update/cache-miss costs according to their actual lifetime and validate different unseen routes within each bucket.

## Dependency-trace implications

For each real input, distinguish host arrival, coarse-route readiness, prepare completion, producer submission, each tile completion, candidate export completion, membership/address processing, raw admission, transfer completion and exact scoring. A tile CUDA event marks score availability, not free availability of IDs to a CPU controller. Measure export, synchronization, deduplication, queue updates and interference, or retain an explicitly optimistic conditional trace. A monolithic graph that offers only final output cannot simultaneously be credited with zero-cost per-tile host interventions.

Evidence: `adaptive_native_producer.py` FullPlan/TilePlan capture paths; `test_adaptive_native_v2.py` prepare/capture/timed ordering; `gpu_full_resident_v6.py` per-query retained graphs and separately reported host packing; `test_cuvs_native.py` ordinary timing boundary; `native8_same2000_custom.py` quality-only graph lifecycle. Frozen sources and results are unchanged.
