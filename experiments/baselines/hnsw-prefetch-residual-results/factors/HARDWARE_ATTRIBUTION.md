# Conditional hardware attribution

Exploratory analysis of the fixed first256 existing fresh queries, not a new confirmation set. All policies use the same frozen16MiB PQ8t cache allocation, per-layout pins/LRU/window, Q1, common exact-distance costs. Ordinary here deliberately retains unused PQ code allocation and is a conditional-resource control; it is not the best full-pool ordinary baseline. All four address-selection policies are free-cost factors.

Parallel sense per page and infinite bank slots are nonphysical counterfactuals. Sense remains2.72µs; link transfer, shared channels, credits, host cache and demand dependencies remain unchanged. No bank/link telemetry sums are interpreted as additive loss.

## gorder

| Policy | Real2slots | Infinite slots | Parallel sense2slots | Both relaxed |
|---|---:|---:|---:|---:|
| ordinary | 160.685361 | 160.685361 | 151.361569 | 151.016053 |
| free | 149.802245 | 149.802245 | 141.130925 | 139.934519 |
| perfect_parent_k2 | 140.428615 | 140.428615 | 133.650774 | 132.330298 |
| visible_page_oracle | 111.832095 | 111.832095 | 107.611521 | 107.325602 |

Free-PQ minus visible-page-oracle gap (µs): real=37.970150, infinite_slots=37.970150, parallel_sense_2slots=33.519404, parallel_sense_infinite_slots=32.608917.
Gap removed by each hardware relaxation, difference-in-differences (positive means it explains part of the policy gap): infinite_slots=0.000000 CI[0.0, 0.0], parallel_sense_2slots=4.450747 CI[3.8441636138197093, 5.0750428692753085], parallel_sense_infinite_slots=5.361233 CI[4.711259563391279, 6.038117916806096].

## porder

| Policy | Real2slots | Infinite slots | Parallel sense2slots | Both relaxed |
|---|---:|---:|---:|---:|
| ordinary | 161.931201 | 161.931201 | 151.427717 | 150.982765 |
| free | 150.954095 | 150.954095 | 141.098859 | 139.921714 |
| perfect_parent_k2 | 141.759345 | 141.759345 | 133.412731 | 132.271438 |
| visible_page_oracle | 112.445198 | 112.445198 | 107.733926 | 107.322242 |

Free-PQ minus visible-page-oracle gap (µs): real=38.508898, infinite_slots=38.508898, parallel_sense_2slots=33.364934, parallel_sense_infinite_slots=32.599473.
Gap removed by each hardware relaxation, difference-in-differences (positive means it explains part of the policy gap): infinite_slots=0.000000 CI[0.0, 0.0], parallel_sense_2slots=5.143964 CI[4.557675276853338, 5.739897735850549], parallel_sense_infinite_slots=5.909425 CI[5.2832978817159, 6.560290512561013].

Default hardware replay matched the original scenario simulator exactly on all output counters for256 queries ×4 policies ×2 layouts. Paired uncertainty uses10,000 query bootstrap resamples, seed20261118. Raw per-query files, policy snapshot and manifest hashes are retained. These are modeled HBF counterfactual latencies informed by separately measured GPU exact-distance components; they are not measurements on real HBF hardware.
