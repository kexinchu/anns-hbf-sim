# Frozen joint-objective control results

All three development arms completed on cloudsys01 and passed independent full-training objective, occupancy, permutation, export-composition, source and input hash audits. Each used the same full 32,768 training queries, initial base-PCA grouping plus trained bank map, seed and approximately 100 million affected-query evaluations. The candidate-restricted FM controller allows worsening moves and retains the best prefix. B permits bank moves, C separate record/page moves, and J also compound moves.

The following is the existing exposed 1,024-query GPU batch128 candidate cohort, replayed one query at a time with the unchanged cold full-page model: 256 banks, 16 channels, 2.72 μs sense latency, 24,000 B/μs per channel, two bank slots, 32 outstanding pages per channel, and 4 KiB response pages. It is not measured E2E latency.

| Layout | Pages/query | Max bank load/query | Service μs/query |
|---|---:|---:|---:|
| Frozen PCA + bank | 749.151367 | 7.416016 | 20.375354 |
| Frozen SET + bank | 759.217773 | 7.591797 | 20.846271 |
| Frozen metric + bank | 763.516602 | 7.501953 | 20.606396 |
| B | 749.151367 | 7.416016 | 20.375344 |
| C | 749.235352 | 7.415039 | 20.373000 |
| J | 749.223633 | 7.416992 | 20.378292 |

PCA minus J service difference is −0.002938 μs, with descriptive paired normal interval [−0.014306, 0.008431]. C minus J is −0.005292 μs [−0.012430, 0.001847]. Neither supports a useful service advantage for J. These intervals describe this already exposed cohort; they do not qualify unseen-query generalization.

| Arm | Fit seconds | Retained moves | Regrouped records | Remapped physical slots | Final records with changed physical page |
|---|---:|---:|---:|---:|---:|
| B | 79.3012 | 1,330 | 0 | 2,641 | 13,205 (0.13205%) |
| C | 75.4181 | 4,564 | 8,093 | 1,029 | 12,680 (0.12680%) |
| J | 73.8327 | 3,422 | 6,290 | 1,262 | 11,181 (0.11181%) |

All arms attempted moves affecting every training query, but only 38.5620%, 55.9753%, and 50.3693% of training queries contain a record whose final physical page changed. Attempted coverage includes reverted moves and is not retained coverage. The native fit times exclude wrapper post-run independent audits.

The move logs confirm that worsening moves were permitted: B/C/J committed 239,852/155,327/113,826 worsening steps before suffix rollback. Their retained steps with unchanged primary objective were 0/2,607/1,875. This supports examination of objective granularity and retained coverage, but does not prove that plateaus caused the outcome. The same finite work budget is not equal convergence, and the tiny changed fraction cannot establish failure of globally optimized FM or of all joint page/bank layouts.

No checkpoint or parameter was selected using these results; the 7,952 reserved queries were not read. The next separately frozen diagnostic checks whether an ordinary bank map transfers to a same-source held-out cohort versus the existing public cohort. It must start from query-free base-PCA grouping and exclude held-out queries from bank fitting.

Evidence: `joint_fit_exposed_test_summary.json`, `joint_fit_move_log_diagnostic.json`, and independently produced `joint_fit_coverage_decomposition.json`. Raw per-query results, ordered request hashes, and frozen maps remain under cloud01 `joint_fit_control_v1/`; no local numerical experiment was run.
