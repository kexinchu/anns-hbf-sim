# Missing1B structural raw-layout control

This is a conventional strong baseline, not a proposed new method. The current1B files are IMI-cell packed; the stronger10M control also rearranges records geometrically within each cell/list. A deterministic cell-local permutation permits a valid virtual diagnostic without a4GB resident address map, provided deployment co-reorders compressed codes and raw records.

The reviewed local references are `baseline/geometry_general.py`, the actual full-resident GPU producer and `resident6/page_model_native6.py`. The baseline agent independently recommends the same recursive maximum-variance axis/median family with deterministic value/original-ID ties. FusionANNS explicitly groups similar raw vectors and coalesces requests to shared pages, supporting geometric packing as a compatible baseline. Its published construction uses nearest-centroid buckets and handles unaligned bucket tails; the recursive partition here is not an exact reproduction of that algorithm. [FusionANNS, §3.4](https://www.usenix.org/system/files/fast25-tian-bing.pdf)

## Rule fixed before this diagnostic

For every IMI cell c, independently of all queries, let P_c be a permutation of **all** its base records. Recursively choose the coordinate with greatest variance, partition by coordinate value with originalID as the deterministic tie key, and use a balanced split at a multiple of31 records. Stop at at most31 records, ordering the leaf by originalID. Lower coordinate index breaks a variance tie. The implementation uses exact integer moment comparisons on uint8 input, with explicit overflow bounds and widened squaring. This is an implementation-level determinism change within the existing geometry family, not a new layout method or bit-identical reproduction of the older float32/argpartition script.

The rule has no trained parameter, query-frequency weight, candidate-membership input or validation feedback. It is defined for every cell before any selected query is evaluated. Computing only cells needed for a diagnostic does not alter P_c; every cell uses its entire membership. No subset of shortlisted vectors is separately packed together.

Keep the existing132-byte record format, cell start page, allocated cell extent, cell count, code-file record start and file parity. A record whose new local rank is j has raw byte address `offsets[c]*4096 +132*j` in file `c%2`. The cell's page padding therefore stays unchanged.31 records occupy4092 bytes: leaf groups are **not** assumed to align with4KiB pages, and every crossing record touches both pages.

## Smallest authorized diagnostic

Use existing validation query1793 only, with its actual qualified16 native candidates at4B/R200k and6B/R50k. Materialize permutations for its317 routed cells one at a time, from all raw base records in each cell. Work is CPU-only, one thread, bounded by one cell plus small chunked integer moments and index arrays; target peak memory below2GB. Save exact per-cell permutations remotely, report read bytes/time, geometry time, maxRSS and permutation hashes. Do not extrapolate one diagnostic's construction cost to a measured full1B build.

First report a **fixed-candidate relocation**: keep the original GPU-selected vector IDs, translate only their addresses through the virtual permutation, and compare unique pages, crossing records, sectors/full-page bytes and the same frozen HBF model/bank function. This isolates the address-layout effect exactly. The logical raw candidate set is unchanged; it is not a newly measured native serving configuration.

The independent baseline agent reviews the script before launch. The script is `geometry_1b_q1793.py`; it never opens confirmation queries, changes existing corpus files or fits layout from query membership. Detailed addresses/permutations stay remote; only source and aggregate JSON are mirrored locally.

## Physical-order tie and quality limitation

Co-reordering code records changes the producer's `(score, input_position)` tie key. Fixed-candidate relocation cannot certify the deployable candidate set or matched quality. A separate deployment-semantics check must use scores from the **same canonical native GPU LUT/ADC producer**, permute them alongside their records, reselect under `(score,new_input_position)` and rerank raw candidates under `(integer_distance,originalID)`. Report boundary-tie changes, candidate overlap and both quality measures. Small materialized code slices should validate that reordering does not change per-record GPU score bits.

A CPU-ADC score file, or the forced-tile diagnostic's CPU-generated LUT scores, must not substitute for the V6 GPU-LUT score array; native rounding can change the boundary. Existing q1793 candidate traces alone do not contain all alternative threshold-tied positions. If the correct full native score array is unavailable, mark this check unexecuted rather than infer unchanged quality from unchanged codebook or fixed-ID relocation. No confirmation data may be used for this diagnostic or parameter choice.

## Deployment feasibility and costs

A deployed index must write raw record `old=P_c[new]` and every chosen compressed representation at that same new local position. Code labels themselves are unchanged; centroid assignments and coarse cell membership stay fixed. Then GPU candidate `(cell,new_local_rank)` directly identifies the corresponding raw record using existing offsets. OriginalID remains inside the132-byte raw record for final output and exact ties. There is no additional per-vector GPU address map.

Per-cell forward/inverse maps are offline construction/evaluation state. A full4-byte/vector sidecar would cost4GB if retained; it must not be omitted from a claimed online budget. This diagnostic's partial sidecars are not deployable free metadata. After a real verified joint rewrite, online lookup uses implicit ranks and does not require those maps.

A full physical build must read all existing raw record payload/padding and the selected code files, compute all P_c, and write equally sized new raw/code files. Its cost includes temporary output capacity, read/write traffic, per-cell sorting, validation and publication of new manifests. Keeping cell extents fixed avoids inventing storage savings from new padding. Co-reordering4B,6B and8B planes together is possible but increases offline code traffic; only serving representations actually resident are charged to online HBM. Never mutate the current frozen files while confirmation is active.

Before calling a new corpus deployable, verify every cell permutation is bijective, raw IDs/payloads and code records remain attached to the same original vector, counts/offsets/file sizes match, original and reordered codebooks match, all GPU score/selection/graph checks pass under the declared new tie key, and quality passes the matched gate. Construction/read/write runtime, peak host/GPU memory and index hashes must be reported from a real build. A virtual permutation neither performs nor measures that full build.

## Evidence boundary

The initial outcome will be one existing-query page-layout diagnostic under a globally defined base-only rule. It cannot establish held-out improvement, full1B construction time, native producer cost, physical HBF speedup or a new mechanism. Its purpose is to expose whether the current IMI-only packing is a weak reference and whether stronger geometry is consequential enough to justify a separate matched-quality build/validation phase.

Construction timing for this diagnostic will be measured while other authorized jobs may read the same storage. It is an observed concurrent-workload cost, not isolated build throughput. Before the real-cell run,16 remote unit cases passed permutation bijectivity, deterministic repetition and all-equal-coordinate original-ID ordering at cell sizes0/1/31/32/62/63/257/1025. The actual-cell run remains gated on the independent source review.

## Completed q1793 diagnostic

Independent source review passed before launch. The exact split is `max(31,floor(n/62)*31)`, a floor-multiple near half, not the nearest balanced multiple. The read-only CPU run materialized317 complete cells containing8,486,331 vectors. It finished in45.16seconds with maxRSS237,224KiB. No full-corpus layout or physical code/raw file was written.

| Existing native candidates | IMI pages | Geometry pages | IMI modeled service | Geometry modeled service |
|---|---:|---:|---:|---:|
|4B/R200k|63,880|42,793|757.952us|508.811us|
|6B/R50k|27,158|14,822|340.363us|196.181us|

The same fixed all-ready HBF model was used:256 banks,16 channels,2 slots/bank, outstanding32 per channel,2.72us sense and full4KiB output. File-namespaced page addresses and all132-byte crossings are included. This is a substantial missing structural baseline on this one existing query, not a measured HBF system or a learned-layout contribution.

### Exact-score-gated virtual code-order tie audit

A separate CPU-only audit reconstructed the **entire** original V6 score array with float32 residual subtraction, separate squaring and16 sequential LUT additions, followed by8 sequential ADC additions. This matches V6's `--fmad=false` LUT arithmetic. It required exact full-array SHA equality before permitting reselection; no tolerance fallback was allowed. Both models passed against their qualified16 native GPU rows:

- 4B score SHA: `2627ef4984e13176ea18457de2df26ae7905498bd588b2db106b379f41c761ef`.
- 6B score SHA: `82c2875ff92c9e384bad57038d716fc32a14ff1396bb0cac42e0ba2b4001bb66`.

Because per-record ADC has no cross-record reduction and each vector stays in the same coarse cell with the same code, co-reordering within the cell permutes these scores. Selection under `(score,new_global_input_position)` replaced one4B boundary candidate among eight threshold ties; the6B boundary had one tied value and no replacement. Exact CPU raw reranking under `(integer_distance,originalID)` produced identical final top10 IDs and distances before/after, with strict-ID and distance-threshold recall both1.0 for this query. The page and modeled-service totals in the table remain unchanged after this virtual reselection.

This tie audit took21.16seconds, maxRSS531,196KiB, on one CPU thread. It establishes virtual code-order selection/quality for this query using hash-identical native scores; it does not measure a physically rewritten GPU index or its runtime. The existing confirmation run/files were untouched.

Artifacts: `geometry_1b_q1793.py`, `geometry_q1793_summary.json`, `geometry_q1793_unit_tests.json`, `geometry_q1793_construction_totals.json`, `geometry_q1793_tie_audit.py`, and `geometry_q1793_tie_audit.json`. Remote detailed permutations/addresses are under `resident6/geometry_q1793/`; both logs are in `resident6/`. The current full1B reference should not be described as having exhausted ordinary geometric packing based on IMI-only results.

## Frozen fixed16 extension protocol

Root authorized extension to the other15 queries in the already selected qualified16 validation list. `geometry_qualified16.py` reuses the exact `geometry` and `page_stats` functions extracted from the frozen q1793 source; full source and AST hashes are bound in its configuration. The independent baseline agent reviewed the extension before launch and reported no blocker.

A shared offline cell cache binds each permutation to cell ID/count, full bijection, permutation SHA, raw-file provenance, layout SHA and frozen geometry-function/source hashes. It seeds the q1793 permutations without changing them. Every additional cell uses its full base membership; no query-membership fitting is introduced. This cache remains offline diagnostic state, not a free deployed address map.

The runner preserves each query's existing qualified codec/R, route order and candidate trace. It reports fixed-ID relocation separately from virtual code-order reselection. Every codec/query must match its entire original native GPU score SHA before reselection; no tolerance fallback is permitted. Exact original top-R reproduction is also checked before the new physical tie key is used. Raw reranking uses integer distance and originalID. The prior q1793 query is rerun as a parity control while reusing its cache; no new query IDs beyond the fixed16 are accessed.

The process uses one CPU thread, per-cell raw reads and no GPU. Per-query reports and full raw diagnostic traces remain under `resident6/geometry_qualified16/`. Final aggregates must report both paired metric variants, all SHA-gate outcomes, boundary replacements, quality changes, construction coverage and measured read/geometry costs. These remain existing-validation diagnostics, with no held-out generalization, full rewrite or end-to-end claim. The completed1024 confirmation set is explicitly outside this extension.

## Fixed16 extension completed

The exact frozen algorithm completed on all16 preselected validation queries, preserving their original codec/R and route order. All32 complete native GPU score-array SHA gates passed. Virtual code-order reselection changed one4B boundary candidate in total and no6B candidate; all32 final top10 ID/distance hashes remained identical. Both models' sample mean Recall@10 stayed0.9875 and every query remained at least0.9. These are validation-sample equivalence checks, not a population quality qualification.

| Configuration | Mean IMI pages | Mean geometry pages | Mean IMI modeled service | Mean geometry modeled service |
|---|---:|---:|---:|---:|
|4B/R200k|34,056.3125|29,154.3750|407.812us|354.771us|
|6B/R50k|18,054.3125|14,010.6875|232.975us|189.486us|

The fixed-ID relocation and legal virtual co-permuted selection produce identical aggregate page/service values. All16 queries improve modeled service for each codec. The primary model remains full4KiB output,256 banks,16 channels,2 slots/bank,2.72us sense,24,000 bytes/us per channel and **32 outstanding requests per channel**. Earlier wording describing this last limit as global was incorrect; the source uses `inflight[channel]`. The numerical model has not changed.

The shared diagnostic cache covers4,893 cells and30,443,344 distinct vectors, including the317 q1793 seed cells and4,576 newly constructed cells. Recorded raw payload reads for construction total4,018,521,408 bytes. The sum of measured construction reads is22.478seconds and geometry computation70.398seconds, including the previous q1793 seed construction; those sums are not the new process's wall time. The extension itself ran90.327seconds, maxRSS373,464KiB, on one CPU thread. Its wall time also includes score emulation, quality checks, cache validation and page-model evaluation. Costs reflect concurrent system/cache conditions and are not a full-build extrapolation.

The q1793 repeated score hashes and virtual page totals match its prior audit. No GPU task, full raw/code rewrite or confirmation access occurred. The output is a stronger **partial structural baseline diagnostic**; it establishes neither held-out generalization nor native reordered-index/end-to-end performance.

Sources/aggregates: `geometry_qualified16.py`, `geometry_qualified16_summary.json`, `geometry_qualified16_results.json`, and `geometry_qualified16_paired_changes.json`. Remote detailed permutations and candidate/address traces remain in `resident6/geometry_qualified16/`. All work for this extension has completed.
