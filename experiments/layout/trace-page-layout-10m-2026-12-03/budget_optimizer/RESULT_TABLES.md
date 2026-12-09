# Budgeted optimizer — measured tables

## Budget and coverage

- Stop: `accepted_swap_cap`; evaluated 111; accepted 64; complete affected-query replays 32413.
- Candidate occurrences 386425; unique swaps 384346.
- Evaluated affected union 25084/100000; accepted affected union 16376/100000.
- Final changed training statistics 2089; changed training page sets 6351.
- Physical changes: 128 node positions; 128 pages.
- Peak optimizer RSS 18.25 GiB; logged page-query incidences 520,983,997.

## Training cost

| Phase | Seconds |
|---|---:|
| base_collection_seconds | 293.949 |
| base_index_seconds | 49.556 |
| proposal_ranking_seconds | 0.086 |
| optimization_seconds | 79.051 |
| counterfactual_seconds | 59.786 |
| routing_seconds | 18.843 |
| update_seconds | 0.322 |
| final_collection_seconds | 170.343 |
| final_index_seconds | 78.005 |
| total optimizer process | 684.849 |
| independent evaluation process | 377.129 |

Counterfactual/routing/update times are components of optimization_seconds, not additional totals. Initial co-expansion layout construction is reused and excluded. Final full100k verification is included in total cost but excluded from the50000 proposal-replay budget.

## Training results — all100k, fixed L80,width16

| Metric | Original co-expansion | Optimized | Relative change |
|---|---:|---:|---:|
| pages | 5209.839970 | 5208.956100 | -0.016965% |
| rounds | 10.297520 | 10.295050 | -0.023986% |
| scored | 15629.519290 | 15626.867680 | -0.016965% |
| extra_scored | 10039.979440 | 10038.267550 | -0.017051% |
| expanded | 133.805670 | 133.779790 | -0.019341% |
| cache_bytes | 21339504.517120 | 21335884.185600 | -0.016965% |

All100k ordered answers remain identical.

## Fresh held-out: calibration-selected actual settings

| Layout | L | Test recall | Pages | Waves | Scored |
|---|---:|---:|---:|---:|---:|
| graph_bnp | 96 | 95.17822% | 5658.7522 | 12.11963 | 16976.2566 |
| train_paths | 80 | 95.13916% | 5270.1970 | 10.69019 | 15810.5906 |
| optimized | 80 | 95.13916% | 5270.2192 | 10.69019 | 15810.6572 |

## Recall .95 interpolation

Retrospective adjacent-L interpolation, not a directly measured single setting.

| Layout | Pages | Waves | Scored | L bracket |
|---|---:|---:|---:|---|
| graph_bnp | 5555.5326 | 11.84944 | 16666.5977 | 80–96 |
| train_paths | 5213.8860 | 10.55870 | 15641.6575 | 64–80 |
| optimized | 5213.9088 | 10.55874 | 15641.7260 | 64–80 |

| Comparison | Pages relative change [95% CI] | Waves relative change [95% CI] |
|---|---|---|
| optimized_vs_train_paths | +0.00044% [-0.00030%, +0.00128%] | +0.00035% [+0.00000%, +0.00285%] |
| optimized_vs_graph_bnp | -6.14925% [-9.00779%, -2.72383%] | -10.89251% [-14.32726%, -6.95743%] |
| train_paths_vs_graph_bnp | -6.14966% [-9.00828%, -2.72395%] | -10.89282% [-14.32726%, -6.95743%] |

## Same-L new-test changes: optimized vs original co-expansion

| L | Changed answers | Changed stats | Recall difference pp | Fewer waves | More waves | Mean wave delta |
|---|---:|---:|---:|---:|---:|---:|
| 48 | 0 | 59 | +0.000000 | 0 | 0 | +0.000000 |
| 64 | 0 | 70 | +0.000000 | 0 | 1 | +0.000244 |
| 80 | 0 | 83 | +0.000000 | 0 | 0 | +0.000000 |
| 96 | 0 | 92 | +0.000000 | 0 | 0 | +0.000000 |
| 112 | 0 | 105 | +0.000000 | 0 | 0 | +0.000000 |
| 128 | 0 | 117 | +0.000000 | 0 | 0 | +0.000000 |
| 160 | 0 | 138 | +0.000000 | 0 | 0 | +0.000000 |
| 192 | 0 | 149 | +0.000000 | 0 | 0 | +0.000000 |

Bootstrap: {'attempted': 2000, 'valid': 2000, 'failed_crossing': 0, 'scope': 'paired query bootstrap; fixed trained layouts; retrospective .95 curve interpolation,not a measured deployment setting'}

Training change breakdown: {'changed_node_positions': 128, 'changed_physical_pages': 128, 'queries_fewer_rounds': 76, 'queries_more_rounds': 3, 'queries_fewer_pages': 272, 'queries_more_pages': 1747, 'max_round_increase': 1.0, 'max_round_decrease': -7.0}

![Held-out curves](heldout_curves.png)

![Training coverage](training_coverage.png)
