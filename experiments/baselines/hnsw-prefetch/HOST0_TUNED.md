# Bank-buffer-only supplemental control

This is a separate host-cache-zero resource regime, using the same Gorder page/bank map and causal query traces. It must not replace the primary 1-MiB-cache comparison. No test-based policy tuning was performed.

Screen: ordinary top8 and rank policies, budgets32/64/128, resident-skip false/true,12 configurations on the first32 validation queries. The best2 per family were reevaluated on the first128 validation queries; the best per family was frozen before the first256 independent holdout queries. These subsets trade runtime for evidence; no global optimality is claimed.

| Policy | Frozen window | Skip resident | Mean holdout us | Senses/query | Unused prefetch instances/query |
|---|---:|---|---:|---:|---:|
| Ordinary top8 |32|false|136.818833|778.609375|842.824219|
| Rank overlap |32|false|137.880083|777.820313|855.593750|
| Mandatory matched ordinary diagnostic |64|false|138.225250|851.117188|2093.417969|

Paired ordinary-minus-rank mean=-1.06125us, bootstrap95%CI[-1.622465,-0.512561] over256queries (10000resamples,seed20261117). Rank is0.776%slower. The apparent rank advantage against ordinary window128 does not survive ordinary-window tuning; ordinary window64 also matches the previously reported rank window64 latency. This bank-only experiment provides no positive mechanism residual for rank overlap.

Unused read instances are not necessarily unique false-predicted pages. They include premature reads, rereads, and collateral work never consumed by demand. All bank senses/output bytes are charged.

Files: run_host0_tuned.py,host0_tuned_screen.json,host0_tuned_validation.json,host0_tuned_frozen.json,host0_tuned_holdout.json,host0_tuned_comparison.json. The originally requested wider grid was interrupted when the task scope was reduced. The final checked schema is12x32screen and4x128validation; the old interrupt/mixed log is preserved separately.

## Same-resource future-information reference

A separate6-configuration oracle screen used32validation queries: horizons4/all, windows32/64/128, host cache0, skip-resident-prefetch true. The selected horizon4/window64 was frozen before256holdout queries. This small-screen selection is an achievable witness, not an optimal oracle.

On the same256queries, demand-only T0=224.415958us; tuned ordinary P=136.818833us; feasible full-future oracle W=89.058333us; valid relaxed cold-work lower bound L=20.091875us. Ordinary saves87.597125us. Its fraction of the unknown optimal-oracle improvement is bounded by42.8717%–64.7153%. The64.7153% number alone is capture relative to this achieved witness, not a proven optimum.

All full-page prefetch transfers are charged even without a host cache; a later bank hit may require another output transfer. This conservative legal read-based prefetch does not assume a free sense-only hardware command. Files: host0_oracle_validation.json,host0_oracle_frozen.json,host0_oracle_holdout.json,run_host0_oracle.py.
