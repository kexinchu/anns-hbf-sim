# Native graph controls: measured results

The best native configuration measured in this round is **coupled L512: 1,436.79 QPS at recall .960791**, faster than the measured resident-L768/top64 configuration (1,150.66 QPS at recall .966772). Both pass the same .96 mean-recall floor; their recalls are not exactly matched. The parameter grid is not exhaustive.

The original per-expanded-node external read is removable at this capacity point, but removing it does not guarantee the best throughput. Full R64 adjacency plus PQ256 fits the 8 GiB device budget, and ordinary resident navigation plus terminal refinement is a compatible baseline, not a new HBF mechanism.

All formal rows below use GPU1 (RTX A6000, GDDR6), LAION10M raw squared L2, the same GT, query rows 512–4607, at most 128 inflight queries, at most 5 CPU computation/supply workers, and an 8 GiB algorithm-device / 1 GiB pinned budget. All backing mappings are read-prefaulted before timing. Three timed repetitions follow one warmup. There is **no HBF device** and no device timing model in these results.

| Native organization | Window | Recall@10 | Median complete 4096-query time | QPS | Actual 4 KiB misses/query | Algorithm peak bytes |
|---|---:|---:|---:|---:|---:|---:|
| Coupled R64/PQ256 **L512**, static whole-record GPU cache | 4×32 | .9607910 | 2.85079 s | **1,436.79** | 410.47 | 8,426,356,736 |
| Coupled R64/PQ256 L768 reference, static whole-record GPU cache | 4×32 | .9693115 | 4.72418 s | 867.03 | 612.35 | 8,426,356,736 |
| Resident R64/PQ256, PQ top64 terminal packed-raw refinement | 1×128 | .9667725 | 3.55969 s | 1,150.66 | 50.78 | 8,503,951,360 |
| Same resident/capped design, real async terminal workers | 4×32 | .9667725 | 3.70715 s | 1,104.89 | 50.85 | 8,503,951,360 |

The fixed-L768 comparison reduces actual 4 KiB host-to-GPU page deliveries by **12.06×** and gives a **1.327×** throughput ratio. However, the additional legal L512 configuration is faster than the measured resident configuration, so the earlier ratio is not a win over the best evaluated native configuration under the common mean-recall floor. All such comparisons use a shared recall threshold, not identical recall. We did not exhaustively retune the joint L/terminal-R space, and do not claim a global optimum.

Page-delivery counts in the table are aggregate counters divided by **four passes (one warmup plus three timed passes)** and the query count. They are not separate per-timed-pass byte measurements. They describe the mapped host/PCIe endpoint, not NVMe or NAND operations. CPU orchestration, launch/synchronization, frontier management, selection and refinement remain possible costs; the data does not identify an intrinsic GPU bottleneck.

Every timed repetition has zero process major faults and zero input blocks after prefaulting. Minor faults remain (host allocation and other process activity are included by `getrusage`), so they are not presented as raw-mapping faults. Separate prefault costs were 1.303 s for coupled L768, 1.441 s for coupled L512, 2.190 s for resident C1, and 3.010 s for resident C4. Device context baseline is separate from the table. Pinned peak is 16.78 MB for coupled (including startup cache loading) and 42.47 MB for the capped resident cases. The L512 follow-up also has zero timed major faults/input blocks and the same 8,426,356,736-byte algorithm peak.

The principal B formal runs occurred at remote-clock **15:42:48–15:44:24**. Every process reported the same 400,359,424-byte initial CUDA/device baseline; per-repetition post-search device allocation was identical within each case. The preflight compute-process query was empty. However, no continuous timestamped whole-card activity monitor was saved. These observations show no conflict at the observed boundaries; they do not prove complete exclusivity or exclude short-lived external work. The late R32 accuracy-only tunes ran at 15:52:40–15:53:06, also with stable boundary allocations. See `results/occupancy_evidence.json`.

The L512 follow-up used a stricter isolation guard: an initial attempt correctly refused to start while an unrelated 15,006 MiB GPU process was present. After that process exited, empty-card preflight passed; 36 monitoring records (500 ms sampling, including pre/post records) saw no foreign PID, and postflight was empty. Its initial device baseline was 391,970,816 bytes and per-repeat post-search allocation was identical at 8,816,230,400 bytes. Sampling still cannot exclude shorter unsampled activity. The monitored protocol differs from the earlier unmonitored runs; no precision claim is made beyond the recorded measurements.

The GPU caches are static and trained only on query rows 0–511 plus fixed one-hop graph information. Their allocations follow remaining device capacity: coupled stores 1.4 million complete record pages; resident stores 775,000 packed raw pages, containing up to two vectors per page. Both count the dense GPU cache mapping. No test-query popularity is used. Different cache capacities are an explicit consequence of resident adjacency's memory cost.

## Exact-semantics control

Before allowing the top64 candidate cap, we tested an all-expanded-node refinement control. For all 4096 held-out queries:

- 3,179,034 expanded nodes total, at most 1,291/query, and zero within-query revisits;
- every query's full expanded-node sequence is identical to coupled native GustANN;
- final IDs and FP32 distances are bit-identical;
- recall@10 is .9693115234375.

This is recorded in `full_path_equivalence.json`. It proves that the original exact raw distance calculation does not drive this implementation's PQ frontier or stopping decisions. The later top64 cap deliberately changes candidate semantics, and is compared by matched recall instead. Top64 training recall was .96640625; held-out recall is .96677246. C1 and C4 return identical capped IDs.

The original all-expanded split experiments did not improve zero-delay throughput. Their early async implementation also had two software confounds: a global instrumentation lock wrapped copying, and child threads inherited the orchestration thread's single-core affinity. Both were corrected before the formal rows above. The resident merge kernel also reads adjacency directly and avoids uploading an unchanged next-request vector each round. The final workers use distinct allowed cores 23/25/27/29, with orchestration on core 21. Those early timings are not strong-baseline limits.

## R32 edge controls: initial accuracy gate

These two controls select equal-degree subsets from the original R64 candidate edge universe. They are not a newly built, robust-pruned native R32 graph and are not a full GPU-Starling implementation. Both use compact 132 B/node resident adjacency and the same native degree-32 kernel. The original external layout is fixed; semantic cluster locality does not automatically imply common physical pages or banks.

At L768 and terminal R64 on the **512 training queries**, geometry32 recall is .91250 and local32 recall is .92480. Neither meets .96. Their timings cannot be compared as matched-quality wins. The fixed final L1536/R128 round also failed: geometry32 reached **.942578125**, local32 **.950390625**. Both were stopped automatically before held-out execution. These two subset routes are therefore excluded from further matched-quality performance claims; no additional parameter search was performed. This is not a rejection of macro/local-graph architectures or a comparison against a properly rebuilt robust-pruned R32 graph.

## What the results do and do not support

At N=10,004,480, full R64 adjacency (260 B/vector) plus PQ256 (256 B/vector) is only 5.162 GB. The measured improvement is an existing-compatible organization change within that capacity budget. The raw dataset also fits the physical 48 GB card; the 8 GiB restriction is an experimental resource contract.

The experiment does not establish the need for a new controller, a macro navigation graph, bank-aware placement, or a new FTL. Neither do the R32 subset results reject the full macro/local-graph design space. A future external-graph question should first use a real capacity point where the strongest compressed resident graph cannot fit, while allowing other indexes and representations to retune.

The optional visibility-delay intervention demonstrates sensitivity to a delayed host endpoint only. It is not an HBF configuration, a NAND-sense measurement or an HBF speedup prediction.

## Artifacts

Local source and reproduction instructions: `README.md`, `driver.cpp`, `run_formal_primary.py`, `run_edge_final_round.py`, `audit_run.py`, `extend_cache.py`.

Remote complete artifacts: `/home/kec23008/hbf-architecture-minimal-2026-11-24/b/results/`, with `*.command.json`, every repetition's IDs/distances/found counts, timing CSVs, summary budgets, audits, compact expanded-path binaries and separate traces. The compact formal table is also retained locally at `results/formal_summary.json`. The exact final source/binary is frozen under remote `revisions/formal-affinity-v4/`; executable SHA256 is `ebc56ebfa61263ea51691197f7f995febceaad6bedb147bd26aaa81f14091a66`. Every formal command records that hash. Compact formal output artifacts, including every repetition's IDs/distances, are downloaded locally under `results/` and packaged in `formal_artifacts.tar.gz`. The final L512 outputs, every repetition's IDs/distances, GPU monitor and recall audit are additionally packaged in `L512_artifacts.tar.gz`.
