# Actual8B resident adaptive producer — initial diagnostic

This is a standard stronger baseline. Unlike the prior dummy allocation, this diagnostic loads and hashes both complete8-bit code files for all1B vectors, constructs GPU LUTs, reads actual codes, and performs exact candidate selection. It does not establish a qualified8B operating point or a new mechanism.

## Input and ownership gates

`test_adaptive_native.py` requires the atomic complete marker,1B vectors completed/expected, a successful256-cell independent recoding audit, and both full-file SHA values before opening code outputs. Layout, coarse-centroid and serialized quantizer hashes must match the build manifest; canonical book content is checked separately. Every actual code file is hashed again after loading. Ordered route cells/sizes must equal the frozen2000-validation route metadata. Source hashes and input file provenance are rechecked at completion. Only existing validation queries1793 and111 are used; no confirmation data is accessed.

The producer uses uint32 `(count, per-file record start)` metadata and derives file parity from cell ID. Counts and starts are range-checked. All code, book, metadata, pinned input, LUT and workspace pointers remain owned during capture/replay. Across-query sequences retain corpus/metadata/book/input owners but **recreate and release scratch and graphs**; this is not retained multiquery-graph reuse.

## Memory and standard strategy

Before workspace selection, the code allocates the current R's compact132-byte raw records, int64 distances and int32 indices:144R bytes. These buffers are real allocations, but raw gathering, scoring and HBF overlap are not executed. Additional raw-policy state would need to be charged before claiming an integrated system.

The workspace budget is actual runtime free bytes minus an explicit8MiB reserve. Full scores plus the bounded exact selector are used when legal; otherwise tiled exact top-R is available. The diagnostic compares full selection, when legal, with the three largest legal power-of-two tiles. The default capacity policy uses full when possible, otherwise the largest legal tile. **Largest is not automatically fastest**; the measured alternatives are reported rather than assuming a1M tile or granting a free per-query timing oracle.

The final partial tile scans/merges only its actual records. Both full and tiled producers are captured as whole-query graphs including pinned input H2D, compact metadata construction, GPU LUT, ADC, offset/reset work and exact selection. This avoids forcing a CPU synchronization at every tile. Separate phase graphs are used for diagnostic ADC/selection timings and score/prefix validation; their sums are not interchangeable with whole-query graph time. An overlap controller would still need to obtain candidate IDs and pay export/control costs.

The declared routing upper bound is66,964,403 records. Global indices and prefix sums are safely int32; persistent cell metadata uses uint32. Tile-array storage is independent of total routed N. Actual tests here cover N8,486,331 and16,358,778; they do **not** claim a native66.964M stress run. Whole-query graph node count grows with tile count, so the global-bound capture/driver allocation is a remaining stress check rather than being hidden in the array formula.

## Canonical6B interface validation

Before reading8B code outputs, the same interface ran with the actual6GB corpus and an artificial48MiB workspace cap on q1793/q111 atR20k. This deliberately exercised full and tiled paths; it is not the best6B configuration and R20k is not the qualified6B comparison point.

All7 plans passed complete CPU/GPU score-bit equality, every tiled prefix's exact `(score,input_position)` set, warm/phase-graph parity, whole-query final selection, and repeated query-sequence value checks. Scores match the original canonical native V6 hashes for both queries. Evidence: `adaptive_interface6_v1.json`.

## Actual8B allocation and initial costs

The actual code arrays total8,000,000,000 bytes. With R20k raw staging allocated, persistent allocator usage is8,014,532,608 bytes and runtime free memory46,661,632 bytes. The available workspace budget after reserve is38,273,024 bytes. Captured full/q1793 or8M-tile plans leave11,010,048 runtime-free bytes; scratch release restores46,661,632 bytes. No uncharged256MiB flush buffer is used.

| Query | N | Strategy | Whole-query CUDA median |
|---|---:|---|---:|
|1793|8,486,331|full|2.1292ms|
|1793|8,486,331|2M tile|2.2375ms|
|1793|8,486,331|4M tile|2.2169ms|
|1793|8,486,331|8M tile|2.2293ms|
|111|16,358,778|2M tile|4.1062ms|
|111|16,358,778|4M tile|4.0547ms|
|111|16,358,778|8M tile|4.0792ms|

These are five warm whole-query graph repeats per plan, with a concurrent CPU-only2000-query quality validator. CPU route/host packing and raw reranking are excluded; actual pinned H2D/GPU metadata/LUT are included. No isolated timing or end-to-end speedup is claimed. Full8B scores and every prefix/final candidate check passed on all7 plans.

An independent CPU integer-L2/original-ID audit of actual selected positions reports strict and distance-threshold recall1.0 for both diagnostic queries. Raw page counts are13,678/13,724. This is a two-query correctness/quality check, not an8B qualification gate or independent confirmation.

## Reporting correction and remaining controls

V1 main rows/NPZ positions use int32, while repeated-sequence expected-position hashes used int64. Independent review reproduced that exact dtype explanation for the hash difference; selected values were checked equal on every replay. Therefore V1 must not be described as cross-section byte-hash equality. Its immutable results are retained. `test_adaptive_native_v2.py` normalizes main and sequence hashes to int32 and allows the qualified6B/R50k comparison, while preserving the8B R≤20k grid and the unchanged producer kernels.

The same-query, uncapped qualified6B/R50k run completed in `adaptive_qualified6_v2.json`. All eight plans passed the full score-bit, prefix and final candidate checks; the repeated sequence also passed with normalized int32 hashes. Its raw staging allocation is7,200,000 bytes. The driver SHA is `445ab6aef724b8c57e29aa8daeba790c2db1797493834b9035b48b0fd3b43182`; producer kernels are unchanged.

| Query | Full | 2M tile | 4M tile | 8M tile |
|---|---:|---:|---:|---:|
|1793|2.034240ms|2.208832ms|2.129440ms|2.177952ms|
|111|4.354784ms|4.056544ms|3.904608ms|3.980928ms|

These are five warm whole-query CUDA repeats, with the same concurrent CPU validator context and no workspace cap. Full scores fit both6B queries; q111 nevertheless runs faster with4M tiles in this implementation. The diagnostic therefore must not assume the full-score capacity default is the fastest producer. The best observed6B plans are2.034240/3.904608ms versus8B2.129184/4.054720ms, but selecting the best observed plan is descriptive, not a deployable free timing oracle or an isolated paired benchmark. The earlier forced6B/R20k interface and a different16-query mean remain invalid comparators.

A newly identified installed cuVS SelectK control with exact tie repair is being evaluated separately. The custom radix selector's millisecond cost is an implementation measurement, **not an intrinsic selection lower bound**; any oracle-headroom conclusion remains conditional until the stronger compatible selection control is measured with its memory budget.

Sources: `adaptive_native_producer.py`, `test_adaptive_native.py`, `test_adaptive_native_v2.py`. Initial actual8B aggregate: `adaptive_actual8_v1.json`; raw artifacts and original results remain under `resident8/adaptive_native_actual8_v1/`. This work preserves all existing corpus/confirmation files.
