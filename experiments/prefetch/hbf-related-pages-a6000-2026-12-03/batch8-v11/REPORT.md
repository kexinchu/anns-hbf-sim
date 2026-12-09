# B8 simultaneous-arrival full-search results

Eight queries arrive at time zero and share one HBF/HBM model and one RTX A6000. Search executes live; these are co-simulated response latencies, not physical HBF measurements. No arrival-collection delay or existing backlog is included.

| Extra related pages per demand | Mean individual response ms | Mean whole-batch completion ms | Recall@10 | Pages/query | Rounds/query |
|---:|---:|---:|---:|---:|---:|
| 0 | 3.5652 | 4.0868 | 98.5000% | 12065.175 | 8.275 |
| 1 | 5.1161 | 5.8537 | 97.7500% | 19307.200 | 7.675 |
| 2 | 6.0748 | 6.9658 | 98.0000% | 27183.950 | 7.325 |
| 3 | 7.6941 | 8.7727 | 98.0000% | 34882.500 | 7.050 |
| 4 | 9.4715 | 10.7629 | 98.5000% | 42835.825 | 7.075 |

Mean individual response is the mean completion-minus-arrival across 40 queries for each k. Whole-batch completion is the mean maximum completion time across five bursts. If an API returns all eight results together, the latter is its response latency; neither is divided by eight.

Same search as v10: 10M T2I, 200D FP32 inner product, degree64, three vector/neighbor records per4096B page, beam128, width64; exact full-page scoring and once-per-wave exact merge. Graph-related pages are selected independently per demand anchor from its top32 graph-edge-frequency directory, excluding cached/current-demand pages, then union-deduplicated without refill.

HBF/HBM parameters unchanged: 20us HBF sense, three stacks, 2048 read credits per stack, 8GiB HBM model. Shared8192 read/score frames across the entire burst and1024 pages per query score job. Each query has a512MiB cache (4GiB total at B8). No cross-query software cache reuse.

Ready query score/merge/navigation kernels execute as independent CUDA child graphs. Common service spans and child completion offsets are measured live; shared HBF/HBM events continue during GPU service. Navigation uses one packed state transfer. GPU batches are opportunistic and have a completion barrier; this is one implemented scheduler, not an optimal B8 bound. Functional page materialization, parameter preparation and graph construction are excluded as emulator work, matching the prior service-timing convention. GPU memory contention between concurrent physical DMA and score is not directly measured on HBF hardware.

All200 full-search results match v10 answer IDs, recall, page counts, demand-page counts, rounds and every canonical wave-page hash. The first B8/k0 event ledger independently passes request lifecycle, read-before-score, score-before-merge, merge-before-navigation, frame conservation, shared GPU exclusivity, overlap integration and response completion checks.

## B1 driver controls

| k | New driver B1 mean ms (queries80–87) | Prior v10 B1 mean ms (same queries) |
|---:|---:|---:|
| 0 | 1.3629 | 1.2821 |
| 4 | 2.2551 | 2.1473 |

Raw primary.jsonl contains individual response times; primary-bursts.jsonl contains shared-device resource and overlap statistics. See PROTOCOL.md, check-primary.json, ledger-audit.json, SAME_MODEL_AND_DATA.json and provenance.json. Serialized-control pilot outputs are retained separately and are excluded from these tables. The sample is40 queries in five bursts, not a production tail-latency or steady-state load test.
