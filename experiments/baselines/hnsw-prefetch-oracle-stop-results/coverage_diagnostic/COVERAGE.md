# Logical proposal coverage diagnostic

Remote-only, confirmation527 first64 queries,16k nominal QPS,seed20261119,one warmup+one measured cycle. These64 repeated queries are a small diagnostic, not the full held-out performance study. Eight configurations; fourCPUworkers.

Coverage uses the logical union of preissue and prepare targets BEFORE physical window admission. Target pages are HBF-eligible trace demand pages after upper/pin filtering. Cold targets exclude host/inflight pages in a snapshot after current mandatory demands are enqueued but before any prefetch. This is NOT an arrival-hit rate.

|Configuration|Next1 all pages %|Next1 cold pages %|Next1 cold whole-frontier %|Next1+2 all pages %|Next1+2 cold pages %|Next1+2 cold whole-frontier %|Would-filter unique proposals %|
|---|---:|---:|---:|---:|---:|---:|---:|
|gorder_filtered_reclaimed|74.05|67.79|71.36|44.87|38.26|7.08|14.61|
|gorder_future_h2_reclaimed|100.00|100.00|100.00|100.00|100.00|100.00|0.00|
|gorder_pq_reclaimed|74.46|68.74|71.85|45.05|38.77|6.66|14.81|
|gorder_pq_retained|74.66|70.04|72.87|45.21|39.50|6.14|16.44|
|porder_filtered_reclaimed|74.13|67.80|71.44|44.67|38.13|7.03|14.58|
|porder_future_h2_reclaimed|100.00|100.00|100.00|100.00|100.00|100.00|0.00|
|porder_pq_reclaimed|74.30|68.43|71.81|44.76|38.42|6.70|15.00|
|porder_pq_retained|75.04|70.31|73.12|45.30|39.64|6.38|15.90|

First strictly future owner-use distance of COLD logical proposals. Denominator is per-wave unique proposal appearances, not unique physical pages or read allocations. After owner_filter, never is zero by construction; a valid future target can still be evicted, reissued, too late or unused as a physical allocation.

|Configuration|next1 %|next2 %|3–8 %|>8 %|never %|Actual unique removals|Actual phase removals|
|---|---:|---:|---:|---:|---:|---:|---:|
|gorder_filtered_reclaimed|66.90|11.37|11.17|10.57|0.00|11994|13059|
|gorder_future_h2_reclaimed|6.15|93.85|0.00|0.00|0.00|0|0|
|gorder_pq_reclaimed|54.30|9.08|8.95|8.53|19.14|0|0|
|gorder_pq_retained|52.98|8.80|9.32|8.71|20.19|0|0|
|porder_filtered_reclaimed|67.00|11.21|10.91|10.87|0.00|11934|12976|
|porder_future_h2_reclaimed|5.47|94.53|0.00|0.00|0.00|0|0|
|porder_pq_reclaimed|54.06|8.91|8.82|8.67|19.55|0|0|
|porder_pq_retained|52.87|8.84|9.29|9.36|19.65|0|0|

Audit: exact full event-result parity against frozen adapter for Gorder retained instant PQ; future_h2 has100% next1/next1+2 logical all/cold coverage; owner-filter phase removals equal the original adapter diagnostic counter; all instant variants have zero prep/score task count.

Cache capacity changes retain ready-gate and target feedback, so differences between retained/reclaimed coverage are system-mediated, not fixed-target hit-rate deltas. Filter removes owner-futureless proposals, including potential opportunities useful only to otherqueries.