# Source-normalized conditioned cache preparation

Executed exclusively on cloudsys02 CPU, 2026-12-03. No GPU or calibration/test evaluation was launched by this preparation task.

Additional validity gate: these normalized paths still come from the old native binary. The frontier-boundary fix can change paths in every arm. These results are legal old-path diagnostics only, not inputs approved for primary calibration. Primary calibration requires a complete fresh4096-query training export from the validated new binary, or exact equivalence evidence for all4096 paths. An eight-query semantic check is insufficient for this training-equivalence gate. Fresh exports must train into separate directories and cannot silently fall back to mixed old sources.

`prepare_rankings.py` reads the native index header and verifies N=10004480, D=512, entry=2175604 at byte offset24. Query rows0:512 use request events, which omit the resident starter; the script explicitly prepends that node after asserting it is absent. Rows512:4096 use expanded paths, whose initial node must already equal the entry. The manifest records both source transformations and all four input-file hashes. Old rankings are retained remotely as `rankings_INVALID_SOURCE_STEP0`; the first conditioned run is also explicitly invalidated.

Frozen split: training0:4096, calibration4096:4608, test4608:8704. Corrected outputs use `rankings/`; conditioned outputs use `rankings_conditioned_K65536_M342486_v2/`. The latter manifest requires source-normalization fields and recomputes the supplied hot ordering before training.

At page capacity342486, old and new prefixes have exactly the same membership but different ordering. The previously measured capacity remains applicable to these equal-size sets; changed order must be used consistently in new native runs rather than inheriting previous timings. Any later binary allocation change still requires a new capacity probe.

For two disjoint adjacency sets of exactly65536 nodes, the fixed-training-path objective is the sum of nonempty external-request waves across original consecutive32-query contexts, excluding the resident initial step. Hits still advance one native search step.

| Training-only metric | Residual frequency | Wave-trained |
|---|---:|---:|
| Nonempty external waves | 104202 | 95320 |
| External node occurrences | 2151075 | 2205254 |
| Mean misses/query | 525.164794921875 | 538.39208984375 |

Both adjacency sets are strictly disjoint from the same page prefix. The exact additive mean-miss optimum is2151075, attained by residual frequency. The wave-trained set correctly fails to beat this negative control. Its lower wave count trades against more external occurrences; it is not evidence of lower sense count, bank queueing, end-to-end latency, or held-out improvement.

Complete source/output hashes and per-context results: `conditioned_K65536_M342486_v2_manifest.json`. Old/new prefix hashes and membership audit: `step0_prefix_audit.json`. Remote logs: `pivot/rankings_step0_rebuild.log` and `pivot/conditioned_K65536_M342486_v2.log`.
