# Native GPU candidate confirmation protocol

Runner: `native_confirm_full6.py`, mirrored remotely at `/home/kexin/ivf-shared-layout-2026-11-18/native_confirm_full6.py`.

**Root has frozen and launched the1024-query confirmation.** Manifest SHA256 is `bc32b5fb3066b3bc0843776c1494e8374b635b46676b2df535c79b7e96a335ad`; membership SHA256 is `56c5b0ab14f526bbab87f088ee164c0ca8f291ddbc07f36d67b14f35c724cc0e`. Native PID840975 is running on kexin-server. These queries are now confirmation inputs and cannot be reused to tune this comparison. A CPU-only candidate confirmation is insufficient because native GPU LUT/ADC rounding can change the top-R boundary. This runner verifies quality using actual GPU-selected positions from the actual full code corpus, followed by exact CPU integer raw reranking. It measures neither GPU raw runtime nor end-to-end latency.

## Hard freeze gate

Confirmation mode uses `resident6/full6_quality_cost_frozen.json`, or an explicitly supplied manifest. Before importing CuPy, allocating GPU memory, opening query/ground-truth files or generating confirmation membership, it requires `native_confirmation.authorized == true` and exact source/membership contracts. The existing CPU freeze manifest's presence alone is insufficient. Missing and unauthorized manifest rejection tests passed remotely.

Root must freeze the selected widths and the following fields. Do not set authorization or manufacture a freeze merely to exercise this runner:

- Top-level `widths`: exactly `pq8x4` and `pq8x6`, each a list of frozen requested widths. Validated interface values are `[200000]` and `[50000]` respectively. Confirmation reads the manifest values, not these validation defaults.
- Top-level `cascade`: absent or empty. This runner does not implement cascade confirmation.
- `native_confirmation.authorized`: true only after root freezes the configuration.
- `native_confirmation.source_sha256`, `v6_source_sha256`, `bounded_selector_sha256`, `radix_source_sha256`: exact hashes below.
- `native_confirmation.query_ids`: exactly1024 unique integer IDs in[2000,10000), with no overlap with the previously inspected first128 IDs from `default_rng(20261118).permutation(arange(2000,10000))`.
- `native_confirmation.query_ids_sha256`: SHA256 of IDs serialized as little-endian signed int64, in the frozen evaluation order.
- `native_confirmation.route_order`: `numpy_argpartition_original_317`.
- `native_confirmation.candidate_tie_rule`: `gpu_float32_score_then_global_input_position`.
- `native_confirmation.raw_tie_rule`: `integer_squared_L2_then_original_ID`.
- `native_confirmation.layout_sha256` and `book_content_sha256`: hashes below. These are checked before query I/O. The book hash is content-array bytes, not the `.npy` container hash.
- `native_confirmation.file_provenance`: exact dictionary of the ten input-file records described below. Checked before CuPy import/query I/O, again before each query, and before completion.

`file_provenance` maps `code4_file0`, `code4_file1`, `code6_file0`, `code6_file1`, `raw_file0`, `raw_file1`, `queries`, `ground_truth`, `base_vectors`, and `coarse_centers` to dictionaries containing exact `path`, `bytes`, and `mtime_ns`. Root can copy this dictionary from the new validation config or `native_confirmation_gate_tests_v2.json`; `file_provenance(root)` only stats these files and never reads their query/GT content. The query and base file records identify the existing original files, not a new subset file. Any missing key or size/mtime/path change fails closed. Thirty simulated path/size/mtime changes plus missing/unauthorized freeze cases passed,32 rejection tests total. No input file was modified by these tests.

The guard is metadata provenance, not a fresh content-hash audit of all input bytes. Existing full6B encoding/hash audits remain separate evidence. The runner does not hash the132GB raw corpus or base file, and does not claim metadata equality guarantees content equality against deliberate same-size/same-mtime modification.

The exact tested hashes are:

| Field | SHA256 |
|---|---|
| source_sha256 | `b5c6f9d83db3af10da2a6927b257e526a9b4c600326ce3726d533dde3108eea0` |
| v6_source_sha256 | `74d7b5be27a53b73faaa0bf88f58f445af9a8318c6086ad1e0d3a68f15f9807d` |
| bounded_selector_sha256 | `9c69e161526769ac3d8400c12c3e7d67cbe8440ac19defccc937a397af75b073` |
| radix_source_sha256 | `80a1574bc380e03af66ee74136b5138e05cb13de27f8a3f87353f8dc605d253c` |
| layout_sha256 | `f8edc5d3e0b3eed3af6a2124960dfa880564e25b2b0e2d055ab942277e92b51c` |
| book_content_sha256.pq8x4 | `8b110e90f580c5ed238046889819c954b29102db98d0f12494103d1c7faef363` |
| book_content_sha256.pq8x6 | `bc622d5627ced707de2687966835bc97e8aa85966d5f406ed6bac9793b5aad83` |

`--check-gate-only` exercises source/membership authorization and the file metadata guard without opening queries or allocating GPU memory; full execution subsequently checks layout, books, excluded128 membership and model widths before query access. Source changes invalidate the freeze. Confirmation results use the complete manifest hash; resuming with changed provenance is rejected.

## Native computation and exact-quality contract

The runner extracts the literal GPU kernels for metadata, LUT and global ADC from the hash-pinned authoritative V6 source. It uses the actual full four-byte or six-byte code files, one corpus resident at a time, and the canonical codebooks. GPU LUT rounding is preserved; CPU ADC estimates do not replace GPU selection. It keeps the original CPU coarse formula and `argpartition(...,316)[:317]` cell order. No coarse-distance reordering is introduced.

The candidate rule is top-R under GPU float32 score then global input position. The bounded exact selector replaces V6's four N-sized scan arrays while preserving the selected set; output positions are sorted only for deterministic downstream gathering. This is a quality-equivalent selection implementation, **not the V6 timing implementation**, so V6 timing must not be attributed to this runner.

Each requested R is capped to `min(requested_R, routed_N)`, and actual_R is recorded. Exact raw records are132 bytes: original4-byte ID plus128-byte uint8 vector. Distances use int32 coordinate differences/squares with int64 summation; final top10 order is `(integer_squared_L2, original_ID)`, never selected-input-position ties. Strict original-ID Recall@10 and distance-threshold Recall@10 are both recorded; the latter does not silently replace the primary gate. Page counts include crossing records.

For every query/width, ordinary and two captured executions must match complete GPU score hashes and selected positions. In validation mode, CPU lexsort of those same GPU scores additionally verifies the exact selected set. Confirmation mode uses the tested exact selector; it does not fit widths or inspect alternative configurations beyond the freeze.

## Bounded ownership across1024 queries

The score buffer is allocated once per model to the unconditional sum of the largest317 physical-cell counts:66,964,403 float32 scores. The selector allocates O(N/256)+O(R) storage, not four additional full-N arrays. Global metadata, coarse centers, book, query buffers, LUT and output storage are also reused.

Only one query graph is alive at a time. Every captured pointer references an owned persistent array or its live view. The stream synchronizes and the graph is destroyed before the next width/query changes views. Corpus/model owners are released before loading the other model. Thus1024 query graphs and their workspaces do not accumulate.

Observed validation allocations:

| Model | Allocator used/reserved bytes | Runtime free bytes |
|---|---:|---:|
| Actual4B corpus plus reusable buffers |4,296,628,736|3,771,203,584|
| Actual6B corpus plus reusable buffers |6,296,540,160|1,751,646,208|

After each model was released, the CuPy allocator reported zero used/reserved bytes. These are allocation snapshots, not profiler-derived peaks. Host score copies, integer raw arrays and trace compression are quality-validation work and are not serving-latency measurements.

## Completed existing-query interface validation

Only existing validation queries111 and354 were used. Both models passed complete warm/graph score and position parity and CPU lexsort of the GPU score array. CPU integer raw reranking gave:

| Query | Routed N |4B requested/actual R|4B strict recall|6B requested/actual R|6B strict recall|
|---|---:|---|---:|---|---:|
|111|16,358,778|200,000 /200,000|1.0|50,000 /50,000|1.0|
|354|180,079|200,000 /180,079|0.7|50,000 /50,000|0.7|

Distance-threshold recall equals strict recall on these two cases. This verifies the interface and cap, not the1024-query quality gate. The original validation artifacts remain immutable under `resident6/native_confirmation_validation/` and local `native_confirmation_validation.json`. The provenance revision writes its separate validation output under `resident6/native_confirmation_validation_b5c6f9d83db3/`; its gate tests are `native_confirmation_gate_tests_v2.json`. The source hash is part of the validation output directory name, so revised source never silently resumes the old configuration.

After final source tests and root freeze, `/home/kexin/GPU-CPU-ANNS/.venv/bin/python native_confirm_full6.py --mode confirmation` was launched. Results are atomic/resumable at `resident6/native_confirmation/results.json`, with separate raw traces by model. Preserve the manifest and source throughout execution; summarize quality only after both models finish. This is a family-only4B/R200k versus6B/R50k confirmation, not a global-best claim while full8B validation remains pending.

## Provenance revision validation completed

The `b5c6f9d83db3...` revision completed all four existing-query/model cases. Route hashes, complete GPU score hashes, selected-position/address hashes and all quality fields exactly match the preserved original validation. The32 gate-rejection tests also passed. New aggregate evidence is `native_confirmation_validation_v2.json`; its `config.file_provenance` is the exact ten-file dictionary required by the freeze. GPU is released to root. Fresh1024 remains unopened, and this agent has neither created an authorized manifest nor launched confirmation.
