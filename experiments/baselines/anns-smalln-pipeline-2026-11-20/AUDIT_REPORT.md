# Independent final report review

PASS, closed. Final RESULTS.md re-read after completion and causal-scope updates. No blocking claim/scope errors remain. SHA256: `3165ba47ab55cdc93484e27e52f2cd9ee772c3a5f267c8cacbd2d9e172ebb372`. No additional experiments requested.

- T2I scalar precision and original top10 sets preserved; BIGANN original uint64 distance/ID keys preserved.
- T2I tuning uses separate validation; historical confirmation queries correctly not called untouched scientific holdout.
- Main confirm, pipeline and once/preprepare controls reported as separate paired cohorts; no subtraction across rounds.
- BIGANN resident ms/batch versus finite-stream total ms kept separate. Pipeline uses same three-slot budgets and no artificial flush; resident graph has external32MiB perturbation.
- Primary host-staging/H2D intersections distinguished from absent kernel/H2D overlap; pinned-ready uses additional host allocation and excludes preparation.
- All30 interval results independently recomputed from raw timestamps; captured spans not substituted for ordinary endpoint latency.
- T2I24 original-binary attribute status tuples allzero; original/once device SASS text perkernel identical. Single-hostthread/singledevice use means oncewrapper staticconfiguration limits do not affect these runs.
- No hardware-utilization, GPU theoretical lowerbound, HBF bank/sense/link or fullNVMe ANNS bottleneck claim inferred from these consumption/hostpayload experiments.

Evidence limits:

- Finite implementations and finite validation search do not establish a global strongest baseline.
- Repeated control performance is measured on an unlocked-frequency GPU; small differences do not isolate intrinsic hardware effects.
- T2I profile correctness relies on runtime assertions; no perprofile answers archived, unlike main/pipe/control outputs. Source manifest is postrun provenance, not independent immutable runtime attestation.
- Observed interval overlap is not itself a causal accounting of ordinary wall-time improvement.
