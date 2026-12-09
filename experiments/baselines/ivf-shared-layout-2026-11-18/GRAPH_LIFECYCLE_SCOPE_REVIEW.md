# Native producer lifecycle scope

Read-only source audit; no new GPU execution. Sources inspected: `adaptive_native_producer.py`, `test_adaptive_native_v2.py`, `cuvs_native_producer.py`, and `test_cuvs_native.py`.

## What current measurements establish

The custom producer allocates scratch and captures graphs after the diagnostic query's route, N, block count, tile count and tail size are known. `capture()` executes a warm setup/ADC/selection and builds both phase graphs and a whole-query graph. Whole-query timing then launches that retained graph repeatedly. It includes query/route H2D, metadata construction, LUT, ADC and selection inside the graph. It excludes CPU coarse routing, host `prepare`, raw staging resize, free-memory probing, scratch allocation, warmup, capture/instantiation and teardown. Its wall measurement is launch-to-completion for the prepared graph, not a normal unseen-query entrypoint.

The repeated-query sequence shares corpus, codebook and persistent metadata/input owners, but recreates scratch and graphs for each query. It proves ownership and numerical reset behavior; it does not demonstrate amortized graph creation or a retained graph bank serving unseen query shapes. In particular, full-plan grid/block count and selection N, and tiled-plan loop length, offsets and tail merge sizes, are captured from the current query. Reuse across arbitrary shapes requires an explicit update or shape-bucketing implementation and its measured cost.

The cuVS interface executes ordinary API launches. Its timed interval includes setup/H2D/LUT/ADC, selection and tiled gather/copies; CPU launch gaps appear in the enclosing event/wall interval. However, plan construction, allocation and resource creation occur before the interval. Warmup establishes the library workspace pool. Thus it too is a prepared-plan measurement, albeit without graph capture. Ordinary versus graph timings cannot alone select the strongest unseen-query producer.

These observations do not invalidate recorded numerical checks or actual corpus capacity. They limit timing scope. Neither route time measured elsewhere nor CPU raw-refine time may be added to produce a claimed measured serving E2E result.

## Smallest common normal-entrypoint reference

Use a single-query-at-a-time worker with the actual corpus, codebook, metadata, pinned query/route input, a maximum-R raw area and a fixed legally sized scratch arena retained across queries. No raw staging resize or allocator flush is necessary in the common path. Reserve and report every selector's output/workspace/pool and context headroom. Pick a capacity policy from validation, not the fastest plan observed for each test query.

For the smallest prefix comparison, begin with query plus a common already-computed ordered route on the CPU; explicitly exclude coarse routing for both paths. Start wall timing before host metadata preparation, N/tail updates and plan dispatch. End only when native selected positions are ready on device. Include H2D, setup/LUT, ADC, all selection/merge work and necessary control. Report CUDA intervals alongside wall time. Do not include diagnostic CPU reference or exports inside production timing; add required consumer/export work if the next production stage uses it.

Use ordinary custom launches and ordinary cuVS first, with the same reused bounded arena and dynamic per-query active lengths. The existing custom `TilePlan.execute(captured=False)` is a phase-validation helper: it synchronizes between tiles and sums separate event intervals. It is not the appropriate production reference. A production ordinary path enqueues the tile loop on one stream without intermediate host waits, then records one completion event, as the cuVS adapter does. Selection scratch sized for capacity must use the current N and tail count without reading stale padding; verify changing shapes, capped R and repeated query sequences.

Graph acceleration remains a legitimate additional control if implemented as reusable shape-bucket graphs, explicit node updates, or another normal dispatch path. Count update/lookup/instantiation misses and memory; do not silently grant a newly captured per-query graph at zero cost. A graph-cache hit policy and an unseen-shape miss policy must be defined before quality/performance evaluation. Generic selector/graph engineering is baseline completion, not an HBF mechanism.

Frontend clarification: device-ready selected IDs are the valid producer-prefix endpoint. CPU ID export is not automatically required by on-package HBF. The full deployment must specify and charge an accelerator-side address/coalescing frontend or an explicitly chosen CPU-managed alternative; see `HBF_FRONTEND_DEPLOYMENT_CONTRACT.md`. Simulator CPU callbacks are not proof of an architectural CPU round trip.

No new benchmark or implementation is authorized by this audit; the data agent's CPU HBF replay has priority and GPU timing remains fenced until that work finishes.
