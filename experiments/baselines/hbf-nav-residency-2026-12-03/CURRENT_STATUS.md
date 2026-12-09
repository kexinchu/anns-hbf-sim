# Evidence status

The requested bounded comparison is complete; see REPORT.md for the final audited results. All experiments and numerical preparation executed remotely on cloudsys02. Foreign GPU jobs were not interrupted. No experiment watcher remains active.

Final native time/trace/events and independent output/physical-copy/wave audits passed for all four arms using the common seed and unique-candidate revision. Median 4096-query CPU-memory/PCIe wall times were 7584.30 / 7676.17 / 7692.34 / 10178.90 ms for page / hot adjacency / critical adjacency / pivot. All repetitions passed strict recall 0.96 and the 4 GiB budget. Critical adjacency saved only 15 external waves versus hot adjacency, while adding 10668 page deliveries and 10678 senses in the explicitly conditional fixed-order 512-bank/two-slot model. No new HBF-specific mechanism benefit was established. Historical intermediate failures below remain for provenance; the final report supersedes their pending status.

## Established so far

- The synchronized, documented-sentinel official endpoint completed the frozen held-out 4096-query test with three repetitions: strict recall 0.97104492 / 0.97121582 / 0.97124023; complete loop wall 1.55028 / 1.54990 / 1.55232 seconds. RMM peak 4031687168 bytes, sampled algorithm physical peak 4062183424 bytes, CUDA context 385679360 bytes separately. These are actual host-memory/PCIe results, not HBF latency. Per-batch safety synchronization, validation overhead, no raw cache, and no page coalescing are explicit limitations.

- Native frontier validity and queue-bound revision passed the common semantic and eight-query pivot gates on A6000. Subsequent full pivot training exposed duplicate answers caused by an unmarked initial entry. A further common seed/unique-candidate revision has compiled but requires new GPU validation; the previous gates do not certify it.
- The revised native binary generated all 4096 training paths under a 4 GiB algorithm budget. Every path matched the corrected earlier training source. Training and test queries remain separate.
- Conditioned adjacency caches use the same record-cache prefix and equal adjacency capacity, with no overlap. On training traces only, external-request waves are 104202 for residual frequency and 95320 for the wave objective; external accesses increase from 2151075 to 2205254. These counts do not establish sense savings or latency improvement.
- Official compressed CAGRA with legal input/output synchronization passed three calibration repetitions at recall@10 0.9697265625. RMM peak was 4156205056 bytes and sampled algorithm physical peak 4196401152 bytes, under the 4 GiB budget. The full graph can therefore be resident at this particular workload/budget/quality point; external navigation cannot be assumed necessary.
- CAGRA candidate sets vary across legal synchronized repetitions. Common-ID approximate scores agree, and same-candidate refinement with 512 versus 1024 supplied vectors agrees bitwise. Per-repetition quality and outputs must be retained.

## Evidence explicitly withheld

- Full pivot training failed answer uniqueness (197 of 4096 queries). No pivot training manifest or performance result was published from that run. Actual repeated expansions remain in the trace; they are not removed by CPU analysis.
- The first synchronized official held-out test stopped on tail padding. Two queries had 974 and 1015 valid candidates, both sufficient for the unchanged refinement count 512. Version-matched official source confirms UINT32_MAX plus maximum distance as the insufficient-output sentinel. The revised implementation must handle only that documented padding and redo calibration before testing; K, R and recall thresholds are unchanged.

- Earlier CAGRA event timings and endpoint003 outputs have unverified stream semantics and are not current performance evidence. Explicit nonzero-stream experiments crashed; their logs are retained. The supported fallback synchronizes input before search and resources before consuming results.
- Search dispatch-to-resource-sync wall time is not a pure CUDA-event kernel measurement. It must not be added to a CuPy-event sum and labeled GPU active time.
- No held-out performance winner, calibrated HBF latency, or novelty claim follows from the above. The HBF analysis is conditional, with 3 TB/s bandwidth and separately declared sense/bank assumptions.

## Required next evidence

1. Audit and archive the completed frozen official endpoint's page counts and data-ready stage timings; keep search dispatch-to-sync separate from GPU events.
2. Pivot-specific training, fresh allocation checks, and native matched-budget calibration/test.
3. Actual per-arm page deliveries and dependent external waves, with model assumptions separated from measurements.

Static record caches, entry-only pivot navigation, and safe synchronous CAGRA do not reproduce every compatible strong system feature. Compact adjacency pages, dynamic retention and stronger overlap remain explicit limitations before any claim against the strongest combined baseline.
