# Two-phase prefetch: validation-only diagnostic

This post-freeze diagnostic used only validation256 on cloudsys01. No fresh trace or latency was opened; frozen selection and main replay sources were not changed. It does not establish a held-out benefit.

The measured mechanism shows no robust improvement over the tuned frozen ordinary baseline. The tiny validation mean improvement must not be extrapolated to fresh queries.

| Policy | Mean µs | p95 µs | senses/query | wrong prefetch/query |
|---|---:|---:|---:|---:|
| ordinary_frozen | 159.097138 | 229.465976 | 808.559 | 139.672 |
| pq_standalone_frozen | 159.256596 | 225.834877 | 883.660 | 187.988 |
| hybrid_singlephase | 160.531946 | 227.810851 | 865.941 | 170.270 |
| hybrid_twophase | 158.852803 | 225.923665 | 865.676 | 170.004 |
| ordinary_pin0 | 159.762135 | 229.960272 | 839.672 | 144.000 |

Paired bootstrap uses 10,000 resamples of the 256 validation queries (seed20261116). Positive delta means two-phase is faster. These intervals describe this validation sample, not post-selection generalization.

| Reference − two-phase | Mean delta µs | Paired 95% CI µs |
|---|---:|---|
| ordinary_frozen | 0.244335 | [-0.329822, 0.834275] |
| ordinary_pin0 | 0.909332 | [0.339266, 1.513157] |
| hybrid_singlephase | 1.679142 | [1.443261, 1.923944] |

The two-phase policy issues current queue0 neighbors after demand enqueue, then computes the measured PQ preparation/scoring while existing I/O progresses, then issues predicted-new plus remaining queue neighbors. No nonzero time advances before policy preparation. Both stages share the same outstanding set, bank buffers, channel credits and cache; the first stage consumes the same per-wave admission cap. No request is cancelled for free. Maximum admitted pages per wave was128.

Gorder16MiB, frozen PQ8t new_k2/budget128/pin0 was converted to hybrid queue_k8; single-phase hybrid uses the identical specification. The frozen ordinary performance reference has pin0.5; the extra pin0 ordinary control isolates that difference, while each method keeps its own same-total-memory accounting. Graph controller costs remain equally idealized. GPU costs come from the frozen remote A6000 profile: real query preparation and frontier scoring are charged, alongside pure exact-distance barrier work; HBF service is modeled rather than physically measured.

The unchanged ordinary and standalone implementations exactly reproduced their frozen validation mean latency (both differences 0). Compared with the tuned ordinary reference, two-phase increases senses from808.559 to865.676 and wrong prefetches from139.672 to170.004 per query. Its mean advantage is only0.244µs and the paired interval crosses zero. Relative to single-phase hybrid, scoring overhead falls43.599→42.051µs/query because more subsequent frontiers become ready and skip approximate scoring; this is included causally, not a free scoring assumption.

Artifacts: `twophase_validation_complete.json`, `twophase_scenario_simulator.py`, `twophase_remote_experiment.py`, `twophase_validation.py`, `twophase_pin0.py`. Final data SHA256: `5add0216a686528b5f992e516ed092d78b2a00f4bc8efe8b0e864fe0589fb5ef`. No further configurations were tested.
