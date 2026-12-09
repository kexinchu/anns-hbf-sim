# Frozen adaptive policies:512-query test

All four pre-calibrated policies pass the declared empirical gates: mean recall>=.95 and at least90% of queries with recall>=.9. The512 test queries are disjoint by ID/content from this policy's256 training/128 calibration, but historically appeared in public benchmark work; this is not a pristine benchmark. No model or thresholds were changed after test.

| Policy | Recall | Fraction>=.9 | Actual producer µs | Modeled HBF µs | Conditional sum µs |
|---|---:|---:|---:|---:|---:|
| Fixed R50k | .963281 | .912109 |487.163|234.108|721.271|
| Ordinary N-only | .961719 | .908203 |486.761|187.556|674.317|
| LAET-derived R predictor | .963281 | .912109 |825.505|233.611|1059.117|
| Recall-confidence predictor | .962109 | .912109 |916.831|221.834|1138.666|

N-only selects R20k307times and R50k205times. Its paired mean saving is46.954µs (6.510%), descriptive bootstrap95% interval[42.356,51.691]. LAET-derived chooses20k/50k/100k at8/480/24queries; confidence232/44/236. Their feature/inference costs are actually executed inside the producer endpoint. Both are slower despite using the legal coarse-router score reuse and cached LightGBM single-row C API. This is an implementation result, not a general claim that learned budgets cannot help. LAET here is a documented transfer from published nprobe prediction to fixed-index rerank width, not a faithful reproduction.

Point passes are not robust guarantees: fixed's Wilson95% interval for the fraction meeting recall.9 is[.8844,.9337]; N-only's is[.8801,.9303]. Per-pass producer means drift materially, and the JSON retains all three pass means and same-pass paired comparisons. Confidence intervals are descriptive, conditional on these measured passes; hardware clocks were not controlled. Per-query median-of-three producer times and modeled full-page HBF service are used. Common routing, actual raw scoring, physical HBF and queueing are excluded: this is not end-to-end latency.

The separate fixed-arm extraction shows R20k passes this test(.959570 mean/.90625 goodfraction), with a587.510µs conditional sum in that separate run. It failed the prior calibration criterion and was not retrospectively substituted for the deployed fixedR50k comparator. Test-informed choice of R20k is hindsight evidence; cross-run costs must remain separate.

For the modeled two-query bank state, exact dynamic programming over the same512queries and the same three fixedR actions enforces totalmiss<=256 and badqueries<=51. Both cold-optimized and burst-optimized allocations chooseR20k for every query. Evaluating the cold-optimal allocation in the burst state versus reoptimizing for that state gives **0µs** additional allocation benefit. The corresponding cost-shift-range bound is1.704810µs mean. This isolates state value inside the tested finite family; it does not conflate prediction error with bank-state benefit, establish a population oracle, or rule out other workloads/mechanisms.

Artifacts: `strong_policy_test_final_summary.json` (source/input hashes, all policies, per-pass comparisons, Wilson/bootstrap intervals) and `state_same_feasible_oracle_summary.json`. Raw query/candidate data and all computation remain remote. Policy bundle SHA f71959b4ae91c25ed9dba42b5ddd6230b636e356637f83814204abb882b1139f was frozen before test.
