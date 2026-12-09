# Frozen ordinary bank-mapping learning curve

The single predeclared nested curve is complete. Four maps use unchanged query-free base-PCA page groups and the same ordinary bank mapper. The sizes are 1,024 / 8,192 / 31,744 / 126,976; the third map is reused from the leave-out experiment. New learn queries were selected once from a fixed random order, excluding original training IDs/content and public query content. Public content exclusion is not candidate generation or evaluation of the reserved queries. The original 128-query GPU candidate IDs and score bits matched exactly before generating the new 95,232 traces with the frozen native policy.

All four independent audits passed exact candidate membership, held-out exclusion, full10M page grouping, capacity5, physical-page permutation, touched-bank quotas and untouched-slot preservation. The sampled page-pair artifact froze before any new-map evaluation. All numerical work ran on cloudsys; raw data remain remote.

| Training queries | Same-source heldout service μs | Saving vs own stripe | Public service μs | Saving vs own stripe |
|---:|---:|---:|---:|---:|
| Stripe | 21.421000 | — | 21.385208 | — |
| 1,024 | 21.993406 | −2.6722% | 21.975250 | −2.7591% |
| 8,192 | 21.667042 | −1.1486% | 21.480510 | −0.4456% |
| 31,744 | 20.592656 | +3.8670% | 20.449698 | +4.3746% |
| 126,976 | 20.024625 | +6.5187% | 19.793958 | +7.4409% |

At the largest size, paired stripe-minus-map savings are 1.396375 μs, descriptive normal95 interval [1.197593,1.595157], for same-source heldout, and 1.591250 μs [1.396298,1.786202] for public. Mean pages stay exactly755.678711 and749.151367 respectively at every size. The p95 service remains27.370667 μs for the largest map in both cohorts, equal to stripe; mean improvement does not establish a tail benefit.

The same-source exposure counters use64 fixed uniformly sampled unordered page pairs per query, 65,536 total, and count distinct training queries. Values below are means of per-query fractions.

| Training queries | Page observed fraction | Pair seen 0 times | Pair seen once | Pair seen at least twice |
|---:|---:|---:|---:|---:|
| 1,024 | 0.442704 | 0.932373 | 0.057526 | 0.010101 |
| 8,192 | 0.933205 | 0.697830 | 0.157303 | 0.144867 |
| 31,744 | 0.997677 | 0.477432 | 0.155960 | 0.366608 |
| 126,976 | 0.999927 | 0.288345 | 0.113815 | 0.597839 |

Increasing repeated co-access exposure accompanies improved service for this fixed ordinary mapper. The result contradicts a claim that the observed training-scale range is entirely flat or that page-pair evidence remains universally sparse. It does not isolate recurrence as the cause: training size also changes empirical priorities and the greedy fit. Pair observations do not determine higher-order bank conflicts, and this is not a population-optimal layout curve.

The fixed fitting-reference cohort has only33 and241 in-fit queries at the two smaller sizes; all1,024 are in-fit at the two larger sizes. Its service is21.842771 /19.370885 /11.831844 /13.707792 μs, so it must not be presented as uniformly in-sample across the curve. The larger map sacrifices some old fitting-reference performance while improving both evaluation cohorts.

Construction costs are charged separately: the additional native extraction reported15.9369s search and19.4704s extraction wall; the largest mapper reported154.65s native fit,160.29s wrapper and2,709,976KiB peak RSS. Counter computation took23.8973s for96,454,284 deduplicated incidences; unified replay took61.9259s after mapping/membership audits. Data preparation, transfers, source verification and smaller fits are additional costs in their frozen manifests, not included in native extraction time.

These are previously exposed development cohorts and cold all-ready full4KiB HBF model service times. The curve provides evidence that more representative training can improve an existing placement algorithm; it is not a new mechanism, oracle-gap recovery claim, physical-HBF measurement or E2E result. Any next system allocation comparison must charge the learned directory, actual native lookup/workspace and compatible alternatives on the target workload.

Evidence: `bank_nested_scale_independent_summary.json`, `bank_pagepair_exposure_summary.json`; remote `t2i/bank_nested_scale_v1/independent_curve_audit/` and `pagepair_counter_v1/`. No alternative seed, checkpoint or optimizer was selected.
