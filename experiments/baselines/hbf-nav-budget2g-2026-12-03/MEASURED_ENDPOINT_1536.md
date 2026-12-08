# 32M measured endpoint: fixed1536 MiB placement

This is the remote A6000 result for one fixed official cuVS CAGRA graph32/PQ128 index, B128 ready queries, L4096/K1024, original FP32 squared-L2 reranking, and the same source and provider across allocations. The4096 independent queries are4608:8704. All18 repetitions passed strict recall .96; observed recall was .972534–.972974. Independent CPU auditing found no candidate-set top10 disagreement against FP64 reranking across73,728 query instances; two near-tie internal order differences did not change the sets.

| Allocation | Code / graph / raw cache MiB | Median sum of32 batch services, ms | Median single B128 service, ms |
|---|---:|---:|---:|
| Code-heavy | 1408 /128 /0 | 18653.55 | 571.24 |
| Graph-heavy |128 /1408 /0 |23447.96 |712.30 |
| Navigation balanced |768 /768 /0 |21305.33 |653.20 |
| Three-way balanced |512 /512 /512 |21627.36 |653.60 |
| Raw-heavy |128 /128 /1280 |21916.44 |675.22 |
| Ordinary joint LFU greedy |1536 /0 /0 |19492.56 |595.92 |

`sum_batch_service` includes each request's query supply, official mixed navigation, candidate transfer, required safety checks, CPU cache lookup/gather, raw H2D, distance computation, exact selection and result return. It excludes post-output audits and artifact writes. Those operations create gaps between batches, so this is **not** a continuous4096-query wall time or sustained-throughput measurement. These are host/PCIe endpoint measurements, **not HBF latency**.

Raw caching did reduce real data supply. The512 MiB and1280 MiB raw caches hit9.60% and14.57% of candidate requests respectively. Actual raw H2D per4096 queries fell from approximately8.549GB without raw cache to7.748GB and7.324GB. For the1280MiB cache, the sum of per-batch distinct cold raw4KiB pages was3,550,403, versus approximately4,117,805 without it. Chunkwise cold-page deliveries were3,574,243 versus approximately4,171,959. These are raw-provider counters only, not whole-navigation sense counts or globally unique pages.

The current endpoint favors code-heavy allocation despite raw-cache savings. This observation does not prove a universal HBF optimum. Graph/code backing uses actual2MiB VMM placement; raw caching uses4KiB pages. Navigation kernels contain remote-system-memory stalls, so their active duration is not pure GPU arithmetic. The profiler's first independent batch has cold CPU mappings and launch effects and must not replace the unprofiled distribution above.

All arms had1536MiB placement within a1984MiB shared allocator cap plus64MiB physical reserve. This is an equal-capacity allocation experiment, not exhaustive use of the2GiB upper bound. The separately declared1792MiB sensitivity subsequently completed its independent test and audit on2026-12-04; ordinary joint LFU was slightly faster than code-heavy there. See HBF_CONDITIONAL_FINDINGS.md for the final capacity comparison and its uncertainty. CUDA context is accounted separately. Host16GiB is the pinned-memory cap, not total pageable raw backing or metadata.

GPU1 affinity and VMM graph/code host backing both use NUMA0. CPU-thread placement and raw-backing first touch were not explicitly controlled; this does not establish that every host access is NUMA-local. The currently observed external GPU0 processes started after the main test completed, but GPU1-only foreign-context monitoring does not prove absence of all unrelated historical CPU work.

Evidence: remote `trained-test-l4096-sequence-001/{aggregate.json,raw_provider_summary.json,complete.json,topology.txt}` and per-arm `trained-test-l4096-ARM-001/summary.json`. Local copies of aggregate and sequence results are in `evidence/trained-test-l4096/`.
