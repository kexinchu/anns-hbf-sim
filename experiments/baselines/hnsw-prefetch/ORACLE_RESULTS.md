# Fixed-layout HNSW prefetch oracle results

SIFT1M, independent 1024-query holdout, validation-selected parameters frozen before holdout access. Times are modeled I/O critical-path latency in microseconds, not measured HBF end-to-end latency. Shared layout and bank mapping are fixed per layout. All policies are allowed a maximum speculative window of 128; selecting a smaller window remains within that common budget. Hardware: 256 banks, 2 slots/bank, 16 channels, 32 credits/channel, 2.72-us sense, full 4-KiB outputs, 256-page (1-MiB) query-local host cache, cold initial state.

| Layout | Oracle information | Mean us | Senses/query | Output bytes/query | Unused prefetch instances/query | Evictions caused by speculative bank fills/query |
|---|---|---:|---:|---:|---:|---:|
| Gorder | Top-8 candidate-neighbor pages | 105.1423 | 791.6621 | 3,999,624 | 173.0654 | 259.2812 |
| Gorder | Above + current-frontier neighbor pages | 82.3753 | 729.4180 | 3,151,288 | 0 | 300.2744 |
| Gorder | All future demanded page addresses | 52.7416 | 730.9277 | 3,180,064 | 0.6582 | 301.7246 |
| Porder | Top-8 candidate-neighbor pages | 105.6831 | 810.5361 | 4,105,176 | 189.8379 | 272.4150 |
| Porder | Above + current-frontier neighbor pages | 83.0230 | 740.5312 | 3,188,292 | 0 | 309.4922 |
| Porder | All future demanded page addresses | 53.8116 | 742.3438 | 3,220,480 | 1.9688 | 311.1152 |

Full-future selects unlimited future horizon/window64 for both layouts. Top-8 restricted selects unlimited horizon/window64 for Gorder and window128 for Porder. Two-hop restricted selects horizon4/window128 for both. Every selected oracle has zero trailing-drain latency. All issued work is counted regardless of use.

Bank eviction counts measure occupancy turnover, not a demonstrated causal latency penalty: many victims are dead. Unused prefetch instances include pages evicted before demand and later reread. Oracle selection only chooses addresses with a later demand, so these unused instances are not false future-address predictions. Repeated admission rejection counts are not distinct wasted pages and should not be reported as a bank-conflict rate.

Gorder's two-hop oracle performs slightly fewer senses than the full-future schedule but is about 30.37 us slower. Within these achieved schedules, deeper future visibility primarily improves overlap rather than sense count. Zero unused prefetch in the two-hop schedule does not establish a performance floor or prove optimal scheduling.

## What is and is not an oracle bound

These schedules use future demands to rank/filter pages, which an online policy cannot know before unresolved distances return. The full-future policy also exposes page addresses before their graph discovery. None receives free initial residency, sense work, bandwidth, credits, or extra buffers. The oracle is a feasible future-information witness, not a globally optimal solver. Proximity of the top-8 oracle to ordinary prefetch does not prove ordinary prefetch optimal. Candidate restrictions, frontier-only issue points, FIFO replacement, admission, and future ordering can all limit the witness.

The relaxed cold-start lower bound is 20.3123 us/query for Gorder and 20.6417 us/query for Porder: maximum compulsory sense work on one bank, compulsory output work on one channel, and first-page sense-plus-transfer latency. It relaxes release/dependency/capacity coupling and is not claimed achievable. All 6 x 1024 replay rows satisfy this bound, senses >= compulsory unique pages, exact 4096-byte output accounting, and nonnegative drain tail.

For demand-only mean T0, practical mean P, unknown full-future optimum O, feasible oracle witness W, and legal relaxed lower bound L, L <= O <= W. For positive delta = T0 - P:

    delta/(T0-L) <= fraction_of_true_oracle_gain_captured <= min(1, delta/(T0-W)).

Independent per-query schedules under the fixed shared layout preserve the inequalities after averaging. The common cap is128; the witness choosing64 does not violate budget matching. A tighter feasible W can use min(W_i,P_i) per query because a future-information scheduler can imitate the practical policy. Keep the latency scope identical across all terms.

Evidence: `oracle_validation.json`, `oracle_frozen_selection.json`, `oracle_holdout.json`; corresponding `oracle_twohop_*` files; reproducible drivers `run_oracles.py`, `run_oracles_twohop.py`; invariants `check_oracles.py`. Preliminary interrupted pre-tie-order-fix results are explicitly retained under `invalid_pre_tiefix/` and excluded from this table.
