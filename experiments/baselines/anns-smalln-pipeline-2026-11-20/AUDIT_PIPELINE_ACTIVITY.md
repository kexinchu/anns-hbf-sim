# Independent pipeline and activity checkpoint

PASS: T2I270 pipeline answers/61,440 query outputs, all frozen selections and task/score/partial resource geometry. All30 CUPTI traces independently match interval calculations. All10 BIGANN profile answers match previously audited original reference. Original-library24 attribute-query configurations report success.

| B | Method | Policy | Parts | Streams | Mean endpoint ms |
|---:|---|---|---:|---:|---:|
| 128 | cut_fused | list | 2 | 1 | 16.323837 |
| 128 | cut_fused | list | 2 | 2 | 16.089320 |
| 128 | cut_fused | query | 1 | 1 | 15.207451 |
| 128 | cut_fused | query | 2 | 1 | 27.309662 |
| 128 | cut_fused | query | 2 | 2 | 27.446251 |
| 1024 | cut_sep | list | 2 | 1 | 32.742701 |
| 1024 | cut_sep | list | 2 | 2 | 32.383549 |
| 1024 | cut_sep | query | 1 | 1 | 32.109967 |
| 1024 | cut_sep | query | 2 | 1 | 46.013776 |
| 1024 | cut_sep | query | 2 | 2 | 45.721990 |

## Final paired B1024 controls

All54 control arrays /55,296 query outputs independently match original sets, routes match original hashes, and identical task/scratch geometry holds within each partition policy across serial/async and all three wrapper variants. Both original/once device-code dumps agree per kernel. These paired controls are separate from earlier31.782ms confirmation timing.

| Variant | Parts | Streams | Mean endpoint ms |
|---|---:|---:|---:|
| original | 1 | 1 | 32.955625 |
| original | 2 | 1 | 33.806557 |
| original | 2 | 2 | 33.118005 |
| once_interleave | 1 | 1 | 32.535614 |
| once_interleave | 2 | 1 | 33.754605 |
| once_interleave | 2 | 2 | 33.301900 |
| once_prepare_all | 1 | 1 | 32.735201 |
| once_prepare_all | 2 | 1 | 34.089767 |
| once_prepare_all | 2 | 2 | 33.592512 |

## Evidence limits

- T2I270 pipeline arrays/61,440 query outputs independently match original sets. Per-run route hashes equal archived original routes; pipeline does not separately archive routes for every repetition, so source runtime array assertions remain part of route evidence.
- Same policy/part count serial/async has identical deterministic task geometry,score/partial sizes and plan allocation formulas; sampled allocator/device totals may differ. Do not claim byte-identical runtime allocator state or equal resources across query-vs-list policies.
- All30 captures pass independent integer interval integration and0errors/drops. Hoststaging-H2D overlap and kernel-H2D overlap are separate. Intersections count concurrent intervals, not utilization, causal speedup attribution or capacity.
- BIGANN warm profiles cover full896 payload warmup before capture. Original cold-control profiles are retained separately. Instrumented wall/marker spans do not replace ordinary191.017ms async DP endpoint.
- Pinned-ready adds extrahostmemory/preparation outside control. Ready overlap is not evidence of same overlap in staging-inclusive primary stream.
- T2I20 profile captures source asserts output correctness, but no separate per-profile output arrays are archived. Main and pipeline outputs are independently stored/checked; profiling answer assertion has narrower archive evidence.
- Original binary attribute query statuses all0. Final once-attribute/preprepared B1024 controls pass output/route/resource checks and retain identical device SASS. Their bounded negative result does not prove an intrinsic GPU concurrency limit.
