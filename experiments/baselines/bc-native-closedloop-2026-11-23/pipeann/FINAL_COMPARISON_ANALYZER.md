# Independent final-comparison analyzer

`analyze_final_comparison.py` is local/offline only. It reads the immutable selection JSON, final five-block timing matrix, and completed result tree. It does not import a native runner, invoke a subprocess, modify frozen artifacts, or access NVMe.

```sh
python3 pipeann/analyze_final_comparison.py \
  --selection /LOCAL/final-selection.json \
  --matrix /LOCAL/final-test.json \
  --results /LOCAL/final-test-results \
  --output /LOCAL/NEW-final-audit.json
```

Copy the complete result tree, including `manifest.json`, `rows.jsonl`, `complete.json`, each case's configuration, `summary.json`, and `run.json`. Static page-cache on/off cases additionally need both complete `native_{L}_idx_uint32.bin` and `native_{L}_dists_float.bin`. A missing parity artifact produces a failed ablation; it is never assumed equal from summary quality. `--concurrent-load` records independently known experimental/device interference and blocks definitive10% claims.

The analyzer verifies selection/matrix/runner hashes, manifest case binding, case ordering and uniqueness, exact five-block coverage, frozen adapter/binary hashes, successful run/asset verification,1024 queries, finite QPS/recall/RSS and monitor high-water memory. It keeps all runs; any invalid run makes the configuration invalid. Each frozen cell is checked independently against its original test recall target and memory budget: one failed repeat is sufficient to mark that cell infeasible. There is no test-based reselection or recall interpolation.

Both anchors must bracket every block and use identical settings/fingerprint. A post/pre ratio or inverse above1.15 flags the whole comparison as nonstationary. Flagged blocks remain in all reported observations and intervals. There is no anchor normalization or selective stable-subset headline. This detects one class of drift; passing anchors cannot prove that every intervening run had identical device state.

For each family pair sharing threads/budget/target, both ratio directions are reported. The estimator is `median(QPS_A)/median(QPS_B)`. Resampling uses the same block indices for both configurations. With five blocks, all3125 ordered resamples can be enumerated exactly; the95% percentile interval uses linear quantiles. The output also includes all five paired ratios, both configurations' individual QPS observations, median/range, recall min/max and peak RSS. A supported at-least10% result requires both cells to be eligible, no anchor/load flag, and lower interval endpoint strictly greater than1.10. Five blocks give limited inferential strength; multiple pairwise intervals are exploratory and not multiplicity-adjusted.

Cache-off auxiliaries inherit every parent's frozen quality/resource requirement. The analyzer verifies the same adapter/options except page-cache count becomes0, explicit parent linkage and inherited requirements. Every block's entire1024×10 ID and distance binaries are compared byte for byte, including shape and finite/range/uniqueness checks. A mismatch or missing artifact disqualifies a semantics-preserving cache ablation. These controls do not replace the tuned family envelope.

`test_analyze_final_comparison.py` constructs synthetic artifacts in a temporary directory. Nine tests pass: valid1.25 paired ratio and exact interval; one recall failure; auxiliary inherited-memory violation; last distance byte/value mismatch; anchor drift retaining all blocks; missing result rejection; binary hash mismatch; declared concurrent load; changed selection hash. These validate statistics and fail-closed adjudication only, not any measured system result. No final performance conclusion exists until the real frozen test matrix is complete.
