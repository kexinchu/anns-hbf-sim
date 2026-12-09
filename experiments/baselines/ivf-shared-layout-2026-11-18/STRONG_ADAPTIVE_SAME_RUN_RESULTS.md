# Six-way same-run control

This control is the main timing comparison. It retains the frozen three adaptive policies and measures all three predeclared static widths in the same512-query, three-pass run, with query-index/pass-rotated order and the same resident6GB index/arena. All actual candidate sets match the earlier audited sets; no test-directed fitting occurred. The earlier four-policy run remains archived separately.

| Policy | Producer µs | Modeled HBF µs | Conditional sum µs | Recall | Fraction recall>=.9 |
|---|---:|---:|---:|---:|---:|
| Fixed20k |448.939|139.766|588.704|.959570|.906250|
| Fixed50k |453.671|234.108|687.778|.963281|.912109|
| Fixed100k |456.464|326.114|782.578|.963867|.912109|
| N-only |453.100|187.556|640.656|.961719|.908203|
| LAET-derived |733.220|233.611|966.832|.963281|.912109|
| Confidence |809.037|221.834|1030.871|.962109|.912109|

N-only improves over the calibration-selected fixed50k by47.122µs (6.851%), descriptive paired95% interval[43.411,50.980]. However, it is51.952µs slower than the same-run retrospectively best fixed20k, interval[45.788,58.227]. All three same-pass comparisons have the same sign. The stronger learned controls are slower even with ordinary-router distance reuse and cached LightGBM single-row C API.

Selection scope matters: on the128 calibration queries, fixed20k had mean recall.95625 but fraction>=.9 only.890625, failing the fixed.90 gate. Fixed50k passed .960938/.90625 and was selected before test. On512 test, fixed20k passes both point gates. Reporting this predeclared control is necessary, but calling it the prospectively selected winner would leak test selection. Conversely, claiming adaptive benefit against the strongest observed static width would be false.

All point passes have uncertainty: for fixed20k, the Wilson95% interval for fraction>=.9 is[.87789,.92856], below.90 at its lower bound. These are policy-disjoint, benchmark-informed queries, not a pristine public benchmark. The JSON includes per-pass means, same-pass paired intervals, and p95/p99; intervals are descriptive and hardware clocks were not controlled.

Timing includes the actual closed-loop producer and its required feature/inference path, then adds modeled cold full-page HBF service. Common routing, actual raw rerank, physical HBF and queueing are excluded. This is not end-to-end latency. The earlier zero state-oracle gain remains a separate diagnostic on its original fixed-cost matrix; it was not remeasured or silently recomposed with this run.

Artifact: `strong_policy_test_grid_summary.json`; remote `resident6/strong_policy_test_grid_join_v1/summary.json`. Source and complete input hashes are in the JSON. All computations ran remotely; no model or calibration threshold changed.
