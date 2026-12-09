# Full-inline timing byte certificate

The final selected AiSAQ families are `full-aisaq` and `full-resident`, not compact. For the exact frozen SIFT1M float128/R64/PQ32 index, both allow **per-query completed host bytes = native `n_ios` × 4096**. This is a source/format/completion certificate, not a general AiSAQ formula.

The completed-run loader reports one node per sector, 2820 bytes maximum record length, degree 64, inline 64, no rearranged index and no runtime rearrangement. A record contains 512 bytes full vector, 260 bytes adjacency including degree, and 2048 bytes inline neighbor PQ; padding brings a fetched sector to 4096 bytes. The frozen default has no reorder-data read, filters or disk-PQ full-vector replacement.

In `full-resident`, `cached_beam_search` reads PQ distances from resident codes. Source `src/pq_flash_index.cpp:1835–1850` selects one sector per frontier request; lines 2035–2043 issue one 4096-byte request and increment `n_ios` once. Inline data is present in the sector but not needed by this distance path.

In `full-aisaq`, `aisaq_cached_beam_search` also selects one sector per node (2286–2287). Graph requests are constructed at 2553–2554 and their count is added at 2589–2605. Inline PQ covers every neighbor because inline 64 equals graph maximum degree 64. The inline loop at 2669–2705 consumes all `nnbrs`, leaving no non-inline neighbor in `agg_nnbrs`; the external PQ `compute_dists` call at 2753–2762 is therefore not entered. Medoid/entry-point PQ distances use previously initialized RAM buffers (2420–2455). Cached nodes retain inline PQ as part of their cache payload. Neither cache hits nor previously fetched frontier-buffer hits add an I/O count.

The frozen v3 graph AIO reader checks each completion `res2==0 && res==original_iocb.nbytes`; iocb lifetime spans the completion loop. Any short/error completion terminates the run before a successful summary. Therefore all counted graph requests in successful runs have completed exactly 4096 bytes. This excludes index initialization, training and warmup from per-query counts and is not NAND bytes, unique pages or sense count.

`extract_full_timing_bytes.py` checks frozen control/metrics SHA, exact method/loader metadata, successful run, precision/metric/K, no filters/reorder, and proper `--use_aisaq` routing before deriving bytes. If instrumented `bcstats` exists it additionally requires, for every query, zero PQ bytes/requests and equality of graph bytes to `n_ios*4096`. It rejects other layouts or dimensions. No frozen binary, adapter or experiment manifest was changed.

An offline check against existing tuning cases passed: `reval-b1-69943a24c8303b2c` full-resident, 256 queries, 63.65234375 requests/query → 260720 bytes/query; `reval-b1-b97c7b3703bf7ac2` full-aisaq, 256 queries, 76.62890625 requests/query → 313872 bytes/query. These are existing tuning-case certificate checks, not selected held-out results. Final selected counter/profile outputs must still be checked against the same formula when delivered.

Source upstream commit: `32881764fad3d2a56b337f17d26cbdd2dca4b554`; local frozen patches/binary manifests remain under `evidence/`. Numerical evidence is in `evidence/full-{resident,aisaq}-timing-bytes-offline-smoke-v1-summary.json`.
