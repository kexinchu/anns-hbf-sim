# Exact known queue0 compatibility audit

Post-freeze validation-only audit on cloudsys01, Gorder16MiB, frozen PQ8t standalone + ready-frontier gate. Only the queue0 ranking value changes from surrogate qs[0] to already available exact queue_scores[0]. All other policy, memory, measured GPU costs and modeled HBF service are unchanged. Main sources and frozen selection are untouched; no fresh inputs were read.

| Reference minus exactqueue | Mean µs | Paired95% CI µs |
|---|---:|---|
| ordinary_frozen | -0.159458 | [-0.9280064347827274, 0.6055732210195112] |
| pq_standalone_frozen | 0.000000 | [0.0, 0.0] |

Exactqueue mean latency: 159.256596 µs; senses/query: 883.660156; wrong prefetch/query: 187.988281.

Bootstrap: 10,000 paired validation-query resamples, seed20261117. Positive delta favors exactqueue. Post-selection validation evidence is not a held-out benefit. Graph controller remains equally idealized; latency is GPU-component-informed HBF replay, not measured HBF end-to-end.

Archive audit explains the zero effect: for PQ8t, the stored `queue_scores` field already contains the exact known queue score. Across all16,216 validation waves with nonempty queues, archive queue0 and trace exact queue0 agree exactly (zero differing values, maximum absolute difference0). Therefore this compatible control was already present through the score archive, despite the generic `qs` variable name. Evidence: `exactqueue_archive_audit.json`.
