# Legal same-wave retry attribution

Exploratory fixedfirst256 existingfresh diagnostic,16MiB frozenPQ8t conditional cache, Gorder/Porder, Q1. Baseline and retry both reserve1024B pending-ID storage in the same total memory ledger. Ordinary retains the unused PQ allocation as a conditional-resource control. Shared bank/slot/link/credit/host service and common exact computation are unchanged.

At wave entry, retry snapshots the original candidate order, excludes alreadyrequired/host/outstanding pages, and keeps at most the per-wave total admission budget128 eligible IDs. Completion events refill in that fixed order. Total admissions in the wave and simultaneous speculative outstanding operations are each bounded by128. No new addresses, future reranking, free cancellation or cross-wave pending queue is allowed. A128-entry pending prefix is sufficient because later entries cannot be admitted once the128 total cap is reached;1024B reserves room for256 IDs.

Retry callbacks and graph-controller execution are idealized zero-time here. This measures legal scheduling opportunity, not an implemented end-to-end speedup. The existing oracle candidate-set containment audit does not imply zero timing opportunity.

| Layout/policy | Baseline µs | Retry µs | Gain µs | Paired95% CI µs | Retry-admitted pages/query |
|---|---:|---:|---:|---|---:|
| gorder/ordinary | 160.685361 | 160.677096 | 0.008265 | [-0.005739638637289981, 0.030745354144740115] | 2.207 |
| gorder/free | 149.802245 | 149.509179 | 0.293066 | [0.17665216093419178, 0.42568395147759475] | 6.762 |
| gorder/perfect_parent_k2 | 140.428615 | 140.023492 | 0.405124 | [0.25045496112659726, 0.5787883831964887] | 9.719 |
| gorder/visible_page_oracle | 111.832095 | 111.683991 | 0.148104 | [0.03133140903242862, 0.2656677933036129] | 51.496 |
| porder/ordinary | 161.931201 | 161.924697 | 0.006504 | [-0.003177951664808393, 0.01981170581840922] | 2.414 |
| porder/free | 150.954095 | 150.648380 | 0.305716 | [0.1783482487070758, 0.44628957373907724] | 7.754 |
| porder/perfect_parent_k2 | 141.759345 | 141.229403 | 0.529942 | [0.3213158003917304, 0.7544344953211174] | 10.414 |
| porder/visible_page_oracle | 112.445198 | 112.288535 | 0.156663 | [0.024021057055675473, 0.28536776878950987] | 55.480 |

Each baseline matched original scenario output counters exactly for256 queries ×4policies ×2layouts, using the same newly reserved memory. Synthetic completion-triggered refill tests verified that retries execute and preserve window/admission limits. All runtime assertions passed. Paired bootstrap uses10,000 resamples, seed20261120; intervals are exploratory, not multiplicity-adjusted confirmation.

Artifacts: `retry_simulator.py`, `retry_manifest.json`, `retry_event_tests.json`, `retry_factorial_summary.json`, per-policy baseline/retry query rows, `retry_attribution.json`. No frozen primary result or new confirmation set was modified.
