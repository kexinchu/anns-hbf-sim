# Fixed-v1 native adapter

Source: `fit_main.cpp`, including `fit_control.hpp` and the frozen `joint_score.hpp`. Compilation and every execution are remote cloudsys01 only. Source completion is not fit authorization.

CLI (six positional arguments):

    fit_main MAP_U32 QUERIES_U32 GEOMETRY_U32 LABELS_U32 FRESH_OUTPUT_DIR B|C|J

All arrays are raw little-endian uint32. MAP is the verified initial record→physical-page map, length10M. The evaluator treats these initial physical page IDs as logical page IDs with identity physical mapping, preserving exactly the same grouping and bank assignment. QUERIES is row-major32768×1024 candidate IDs. GEOMETRY and LABELS are the verified immutable original base-PCA page IDs and IVF labels, each length10M. Exact-size/trailing-byte checks reject malformed arrays. Constructor checks query uniqueness, ranges, page occupancy and physical permutation. Geometry membership is built in ascending original record ID order, matching stableargsort.

Budgets are compiled in `Limits`:100M affected-query evaluations,10M calls,100k passes,16bundles,32steps,seed3819. The external `run_joint_fit_control.py` wrapper must bind those values to the frozen JSON and source/executable hashes, verify input hashes, enforce fresh output directories,1CPU/8GiB/30min/2GB limits, preserve partial artifacts, and execute each arm only after root authorization. No config parsed by C++ may silently override these constants.

The supplied output path must not yet exist. If the wrapper has already created an arm evidence directory, pass its absent `native_output` child as FRESH_OUTPUT_DIR. Outputs:

- `final_map.u32`: record→physical page,40MB, independently recomputed objective and full occupancy checked.
- `logical_map.u32` and `physical_slots.u32`: exact final evaluator state for independent auditing.
- `moves.jsonl`: every commit and undo, with canonical move IDs, before/after summed score and charged affected queries.
- `sample_bundles.jsonl`: first64 generated bundles in generation order, including their source category.
- `result.json`: completion marker, initial/final objective, independent full-audit flag, trial/commit/undo work and call counts, passes, kept moves, source diagnostics, timing and moved-record/query coverage.

`ever_moved_records` includes record-exchange IDs and all members of pages whose slots were exchanged, including later undone moves. Retained-change coverage uses only records whose **final physical page** differs from their initial physical page; it does not claim those queries improved. Changed page count is the union of original and final physical destinations of changed records. Final-map bytewise hashes and immutable query identity checks belong to the outer independent audit.

Initialization includes input reads, CSR/evaluator and immutable geometry membership construction. Fit timing includes generation, pre-counting, rescoring, commits and rollback. The evaluator counter covers calls only; generator/precount costs are separately timed. Total timing extends through the final independent audit and most output writes. The wrapper supplies whole-process wall time, peak RSS, return status and exact artifact hashes. An interrupted process without complete validated output must remain incomplete.

No confirmation-query input is accepted by the CLI. Nothing in this adapter implements physical HBF I/O or claims end-to-end latency.
