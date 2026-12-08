# Validation-qualified full-resident pair

The corrected 2,000-query CPU validation selects 4B/R200,000 and 6B/R50,000 under mean recall >= .95 and fraction of queries with recall >= .9 >= .90. This note records the separate native producer measurement on the fixed first 16 validation queries. It does not establish fresh confirmation quality.

On kexin-server, actual full-corpus allocations were 4,000,000,000 and 6,000,000,000 bytes. Mean per-query median cold CUDA times were 0.470922 and 0.499994 ms respectively. Both configurations had mean exact recall .9875 on these 16 queries, using original vector ID to resolve exact-distance ties. GPU and CPU candidate sets had overlap 1.0 for all 16 queries. Warm/graph full-score equality and retained final-four graph-sequence score/selection hashes passed.

The timed graph includes query/route input transfer, persistent metadata gathering, LUT construction, global code gathering and ADC, and exact radix selection. It excludes coarse routing, raw refinement and HBF. The 256 MiB cache flush is outside timing. Pool reservations of 4.730 and 6.730 GB include this optional flush and retained graph workspaces; they are not minimum serving-memory requirements.

A separate q354 correctness regression requested R200,000 but used all N180,079 candidates. CPU/GPU recall was .7; complete selection and graph checks passed. This query is excluded from the 16-query timing aggregates.

Remote root: `/home/kexin/ivf-shared-layout-2026-11-18`. Authoritative sources are `gpu_full_resident_qualified16.py` (SHA256 `08d833c677ee662cd4532423c6a0df54fcbec8a72863ac1b3354ff930c29fbb1`) and `gpu_full_resident_qualified_cap354.py`. Results are `resident6/gpu_full_resident_qualified16_{4b_r200000,6b_r50000}.json`; actual addresses stay remote in `resident6/full_native_qualified16_*_q*.npz`. Aggregate-only copy: `gpu_full_qualified16_summary.json`.
