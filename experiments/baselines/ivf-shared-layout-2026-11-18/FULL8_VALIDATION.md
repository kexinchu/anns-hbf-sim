# Frozen full-corpus PQ8x8 control

The frozen PQ8x8 codebook has now encoded all 1B vectors into two separate files totaling 8,000,000,000 bytes. The CPU build took 3340.73 seconds using four threads, with peak RSS 2,359,044 KiB and observed process I/O of 125.64 GB read and 8.017 GB written. Existing 4B, 6B and raw files were unchanged. The completion marker follows output fsync. A separate audit recoded 225,054 vectors from 256 sampled cells exactly and hashed both entire output files. Source immutability checks use sizes, mtimes and first-MiB hashes, not a full hash of the 132GB raw corpus.

Full-file validation used exactly the frozen 2,000 validation queries, unchanged ordered 317-cell routes and the predeclared candidate widths. No confirmation queries were accessed. Exact raw ranking uses integer squared L2, then original vector ID. The independent root audit checked membership, routes, source/codebook/build hashes, width caps, page bounds and recomputed all published aggregates.

| Raw R | Strict mean recall | Fraction recall >= .9 | Both empirical gates | Mean raw pages |
|---:|---:|---:|:---:|---:|
| 2,000 | .9328 | .841 | Fail | 1603.7335 |
| 5,000 | .95225 | .887 | Fail | 3516.047 |
| 10,000 | .9568 | .897 | Fail | 6164.1295 |
| 20,000 | .9591 | .901 | Pass | 10404.23 |

R20k passes the predeclared empirical gates by only two queries on the fraction criterion (1802/2000 versus 1800 required). Its Wilson 95% interval is [.887132, .913330], so this is not evidence that the population fraction exceeds .9 with 95% confidence. Distance-threshold mean recall is .9593 and its fraction is also .901. CPU query evaluation time sums to 1187.28 seconds; this is offline validation cost, not serving latency.

All four widths reproduce the earlier 128-query pilot's strict and distance-threshold quality exactly. Actual native8B R20k diagnostics q1793 and q111 match the completed CPU same-query recall and page counts, but two diagnostics do not establish native full-set qualification. CPU LUT reduction and native sequential accumulation can differ at candidate boundaries. No native configuration selection or 8B confirmation is authorized by this record alone.

Artifacts: `full_pq8x8_complete.json`, `full8_complete_audit.json`, `full8_validation_summary.json`, `full8_validation_root_audit.json`, `full8_crosschecks.json`. Full code files, per-query records and raw candidate traces remain on kexin-server under `/home/kexin/ivf-shared-layout-2026-11-18/resident8/`.

## Subsequent native same-2000 qualification

Root subsequently froze and ran the custom stable native selector on the same 2,000 validation queries at R20k, with actual 8GB corpus residency, an 8MiB reserve and allocated 2.88MB raw staging. The frozen policy chose a full score buffer when it fit, otherwise the largest legal power-of-two tile. It used 1,954 full and 46 tiled plans. Each actual native candidate set received complete CPU integer-L2/original-ID raw reranking; CPU quality was not substituted.

The completed native run obtains strict recall .9591, distance-threshold recall .9593, and 1802/2000 queries with recall >= .9. It therefore passes the same empirical validation gates with the same narrow margin. This uses the existing validation set, not a new confirmation set, and establishes no end-to-end latency claim.

An independent CPU-only audit checked all 2,000 position/address artifacts and hashes, all stored top10 original vectors, integer distances, tie ordering and GT-derived metrics, plus the frozen plan-policy arithmetic. It independently repeated complete R20k raw ranking on 34 queries selected by a fixed seed plus the two earlier interface queries. All checks passed. Native and CPU strict/distance quality match query by query, but six queries have different raw-page counts; this does not prove historical candidate-set equality. Mean native raw pages are 10404.229.

Root freeze SHA256: `a59a9188a74ec5860b50c012f36750c0068cff7e5bc9bad3002c12ae23306944`. Compact evidence: `native8_custom2000_independent_audit.json`, `native8_custom2000_cpu_comparison.json`; remote primary results: `resident8/native_validation_custom_v1/`. The primary run was neither restarted nor automatically resumed.

## Fixed cold HBF description and narrow capacity-only bound

The existing `legacy_simulate.py` model was frozen at SHA256 `bb12dea9e2b842c150ea4350d5e7cff528cdcdc63eb663357ee623f704103fc3`: 256 banks, 16 channels, 2.72us sense, 24,000B/us per channel, two slots, 32 outstanding requests per channel, cold full4096-byte pages, all candidates initially ready. This is a descriptive model replay, not measured HBF or end-to-end latency. Four CPU workers processed all 2,000 audited native queries in 18.63 seconds.

Mean/p95/p99 modeled raw service is 149.9296/206.8907/234.0907us. The corresponding bank/channel resource lower bound is 149.71424/206.72/233.92us. All query page counts, lower bounds and full-page transfer bytes were checked, and the two earlier independent diagnostic costs match.

The 46 capacity-forced tiled queries constitute 2.3% of queries, **14.0486% of routed candidate work**, 3.31568% of raw pages, and **3.16734% of the sum of isolated raw-service times**. Their mean raw service is 206.4689us versus 148.5986us for the 1,954 full-buffer queries. These are fixed-sample work/service shares, not overlapped or queued latency attribution.

If all modeled raw service were eliminated **only for these 46 capacity-forced tiled queries**, with the producer and all other queries unchanged, the optimistic average saving is at most `9497.568us / 2000 = 4.748784us`. This narrow bound does not apply to general pipelining, deliberate tiling of other queries, changed page/bank layouts, queueing, or population/observed end-to-end latency.

Compact archives: `native8_custom2000_hbf_summary.json`, `native8_capacity_only_mean_cap.json`. Full per-query model rows remain remote at `resident8/native_validation_custom_v1/hbf_descriptive/per_query.jsonl`.
