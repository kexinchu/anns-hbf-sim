# Native tiled producer interface — diagnostic query111

Implementation: remote `/home/kexin/ivf-shared-layout-2026-11-18/fullresident_tiled_diagnostic.py`. Raw artifacts: `resident6/tiled_native6_q111/`; aggregate: `resident6/fullresident_tiled6_q111.json`.

This is a forced-tile diagnostic on the actual resident1B six-byte corpus, using the canonical six-byte book, the existing317-cell route order, R60k and tile1,048,576. It is not the strongest six-byte serving path, not a fresh confirmation query and not an eight-byte timing result. The authoritative untiled V6 baseline remains unchanged.

## Producer implementation

A generic bits-parameterized ADC kernel reads the actual full resident code files by per-cell global offsets. It writes only the current score tile, padding the final tile with infinity. `TiledWorkspace` performs an exact stable merge with the retainedR winners. Device offset, metadata, LUT, corpus arrays, score/ID arrays, stream and both captured graphs remain owned throughout all runs. The kernel supports the existing eight-subquantizer packed representation; changing bits requires the corresponding actual code files, canonical book and quality contract. Merely setting bits=8 is not an executed8-bit experiment.

The LUT is constructed on CPU from the canonical book using the same computation as the stored CPU reference, then uploaded. This deliberately isolates native global ADC plus merge; LUT/route preparation is not included in per-tile device timings. Setup, LUT CPU time, LUT/metadata upload wall time and actual full-corpus loading are reported separately. GPU LUT construction from V6 is not silently included or inferred here.

Each tile records separate ADC and merge CUDA-event durations, plus their combined interval. There is one ordinary execution followed by three captured query repetitions. Full tile scores, winner scores, selected IDs and raw address hashes are checked across all repetitions. The complete GPU score vector must equal canonical CPU ADC scores bit-for-bit; every provisional prefix and the final selected set must equal CPU lexsort under `(score, global input position)`.

## Raw tile schema

Each `tileNNN.npz` is a single warm reference tile with:

- `score_offset`, `score_count`: half-open interval `[offset, offset+count)` in the fixed routed input order.
- `global_positions`: current exact top-R, sorted by global input position.
- `scores`: scores aligned with these positions.
- `raw_file_ids`, `raw_byte_offsets`: explicit logical file namespace and record-start byte offsets in the existing two `cells.bin` files.
- `record_bytes`:132, including4-byte ID and128-byte vector.
- `page_first`, `page_last`: all pages touched by the record; with132-byte records, the range contains one or two pages. Consumers must include the crossing page.
- `raw_addresses`: legacy packed namespace `file_id*(1<<50)+byte_offset`, retained only for compatibility. It is not a physical bank mapping.
- `cells`, `ends`: fixed route order and cumulative cell sizes, for reproducible index translation.

For each touched page p, required byte range is `[max(record_start,4096*p), min(record_start+132,4096*(p+1)))`. Aggregate page counts union both first and last pages with the file namespace intact. Bank assignment and device placement belong to the separately declared HBF model, not these file IDs.

No raw pages are read or scored by this script. Raw gather and exact-refinement fields are explicitly marked unexecuted. No overlap policy or HBF simulator is implemented by this interface.

## Timing interpretation

Exporting provisional arrays, copying full tile scores, CPU lexsort assertions, hashing and compressed trace writing occur outside the device timing events. Their combined diagnostic wall time is recorded per tile. These operations materially separate tiles and affect cache/clock behavior. Therefore the trace is not an unperturbed wall-clock release timeline. The cumulative ADC/merge device intervals may be used only as a declared conditional producer-work schedule, with instrumentation/interference limits retained.

A later overlap experiment must separately charge device-offset/control, provisional-ID extraction needed by the serving policy, page grouping, gather/drain and raw scoring. It must measure any producer slowdown caused by concurrent HBM traffic before claiming integrated latency. Full-score validation export is a diagnostic cost, not necessarily a required production operation.

Future-final-set scheduling receives explicitly future membership. It cannot erase producer work, physical page output, finite staging occupancy, sense commitment or interference. Ordinary overlap sees provisional membership only after the actual tile completes. This interface does not create new address-discovery dependencies: potential raw addresses are already determined by the selected route cells.

## Completed diagnostic result

All checks passed for N=16,358,778,16 tiles and the actual6,000,000,000-byte corpus. Three captured passes sum to4.6432/4.6275/4.6088ms of ADC+merge device intervals; ADC contributes1.149–1.179ms and merge approximately3.46ms. These numbers have the instrumentation limits above. The initial metadata/LUT upload wall time includes the first CUDA runtime/context initialization and is not steady-state upload latency.

Under the existing frozen route order, tile0's provisional60k contains79 eventual final members; tile4 contains17,933; tile5 contains56,994; tile13 contains59,993. These are hindsight membership counts, not an online policy. Coarse-distance sorting would change this order and must use one shared tie contract with fresh parity checks. The final raw records touch27,125 unique file-namespaced4KiB pages, including1,940 crossing records; no physical HBF bank or time is implied. No raw I/O overlap benefit is claimed.

Aggregate evidence is `fullresident_tiled6_q111.json` and `fullresident_tiled6_q111_summary.json`. Source hash and canonical book hash are included. GPU reservation was released after the successful run.
