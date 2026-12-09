# Single-query optimization pilot

- `REPORT.md`: main warp vs order-preserving CTA, coupled vs split lifecycle; measured resident latency and conditional HBF latency are separate.
- `FAST_CTA.md`: conventional CTA block reduction, with a fresh dynamic-search correctness gate and paired wall measurements.
- `request_times.csv`: per-query/per-read-wave absolute request issue time, cumulative advance, and interval from the previous read wave.
- `analysis.json`, `fast_analysis.json`: numerical summaries.
- `events/*/ledger.jsonl`: raw event dependency ledger; `PASS.json` is independently checked, not just process success.
- `gpu_gate.json`, `EVENT_GATE.json`, `GPU_COMPLETE.json`, `EVENT_COMPLETE.json`, `FAST_EVENT_COMPLETE.json`: completed validation stages.
- `sparse_state/`: warm random logical-ID addresses sensitivity check; not a cold-cache experiment.
- `initial_evidence/`: superseded pilot output and the small-page alignment failure; not used in final results.
- `provenance.json`, `SHA256.json`: source/data/configuration provenance and artifact hashes.

Names: A = A-demand (score demanded nodes); Ac = A-cache (score page-mates but admit only discovered graph nodes); B = graph layout plus page-mate navigation; C = trained layout plus page-mate navigation. All use the same execution candidates and budgets.

One query at a time, two frozen queries from the existing test split, reuse the10M index. This is an exploratory mechanism pilot, not a population-level performance claim or a native HBF hardware measurement. Main HBF settings remain conditional. No claim that either CTA implementation or the coupled dispatcher is the strongest possible implementation.

The simulator and GPU script are intentionally separate evidence layers. No physical HBF hardware is present; a latency from an event replay must not be described as GPU/HBF wall time. Resident GPU records are preloaded/packed outside the timed interval; the dynamic host controller remains inside the timing interval.
