# Published SET-refinement baseline

Current attribution correction: the later base-only PCA control is stronger than both SET and the query-learned page layouts on the primary T2I comparison. The historical positive oracle-recovery percentages below use older, weaker comparison layouts and are superseded by `BASE_PCA_ATTRIBUTION.md` and `ORACLE_SCOPE_AND_CURRENT_ANSWER.md`; they are not the current learned-layout recovery claim. The original SET measurements remain valid within their recorded scope.

## Completed T2I larger-training comparison

Both32768-query SET variants have completed. Freeze-uncovered ran8passes/3620.538s, froze2,601,503 records, reduced training connectivity25,885,639→18,524,073 and moved5,423,834 records. All six validation controls now exist: geometry22.144615us; geometry+trainedbank21.327490; ordinarySET22.720302; ordinarySET+trainedbank21.594635; frozenSET22.691365; frozenSET+trainedbank21.463969. The best SET-family variant is frozenSET+trainedbank, frozen by manifest before evaluating test. It was not promoted over the faster validation geometry policy.

On the existing independent1024-query primary test, the fixed SET-family winner reaches759.21875 pages and20.846271us, versus geometry+bank780.54004 pages/20.919177us and query-metric+bank763.51660 pages/20.606396us. SET's0.072906us advantage over geometry has paired bootstrap95%CI[-0.139364,0.273224]; the metric's0.239875us advantage over SET hasCI[0.043079,0.438470]. NativeGPU test candidates produce the same SET service time (page mean759.21777); CPU and GPU candidate-file hashes remain separately recorded.

Using SET as the conservatively stronger observed test competitor gives a metric oracle-recovery interval of1.508%–1.934% with the existing same-CPU-trace witness/lower bound. This is a comparison reference, not test-based deployment reselection; the interval uses recorded rounded oracle endpoints. None is E2E or physicalHBF evidence. The originally stronger geometry validation policy remains unchanged. Sources:hyperpage_complete_validation_comparison.json,hyperpage_t2i_frozen_selection.json,hyperpage_complete_test_summary.json. Later paragraphs retain the earlier stages chronologically; their pending labels are superseded here.

Source: [HyperPage author repository](https://github.com/zhangshea/HyperPage), commit6a9a5d538c1854e3670e7871fd1eec07fc9d4da8. Remote checkout and project-isolated environment are under cloudsys01:/home/kec23008/ivf-shared-layout-2026-11-18/.

The adapter calls the unchanged `hyperpage.layout.refine_layout` with objective SET. Each training IVF query contributes its actual64-candidate set. IVF has no graph edges, so the graph adjacency input is empty; candidate pages still come from the published set-based proposal mechanism. The initial layout is the same recursive geometric layout as the structural baseline. Page capacity10, all10M records, one copy,1M pages, seed20261118, at most8 passes, no persistent host cache. Compare the ordinary and published freeze-uncovered options. This adapts the published optimization algorithm; it does not reproduce its graph search engine, graph-neighbour proposals, or hybrid-cache workload.

Training uses4096 queries,262144 incidences, covering2.5534% of corpus records. Ordinary refinement reduces training connectivity233536→43229 in3 passes, moving370184 records; the source recomputes its objective and checks capacity. The adapter also checks that every page's occupancy matches the initial layout. No validation or test queries enter fitting.

| Variant | Validation mean full-page model time, us |
|---|---:|
| Recursive geometry |6.159865|
| SET ordinary |6.197688|
| SET freeze-uncovered |6.155052|

The freeze-uncovered variant was selected on validation before this baseline's test evaluation. On the existing independent1024-query test split it reaches57.1455 pages and6.244656us, versus geometry57.0859 pages and6.228896us. The small validation advantage does not persist. This test split had previously been reported for other methods; untouched confirmation queries remain reserved for any later positive claim.

These are cold all-ready HBF-model results at2.72us sense,256 banks,16 channels,2 slots/bank,32 credits/channel, full4096B output. They are not measured device or end-to-end latency. The failure applies to this workload, representation, training draw and faithful SET adaptation, not all HyperPage deployments or all learned layouts.

Remote evidence: hyperpage_layouts/*.json, hyperpage_validation64.json, hyperpage_selection.json, hyperpage_pq24_frozen_test.json. Implementation: baseline/hyperpage_ivf.py. Detailed candidate data remains remote.

The wider PQ12/R512 control also completed. Training covers17.9084% of10M vectors over2097152 incidences. Ordinary SET reduces training connectivity1525941→532872; freeze-uncovered reaches957744. Validation model time is14.734906us and14.421031us respectively, both worse than the13.8393us geometric reference. Neither is promoted to test. Thus the result is not limited to the especially sparse R64 training hypergraph.

T2I's32768 independent learning queries are the next stronger training-coverage check. Extract its actual GPU candidate sets at the already selected p256/R1024 configuration and apply the same algorithm, rather than extrapolate the DEEP result or substitute query covariance alone for candidate co-access evidence.

The T2I ordinary SET run has now completed all8 passes in3639.798s, with33,554,432 incidences and73.985% record coverage. Training connectivity falls25,885,639→17,734,018;6,580,737 records move. Source checks and capacity checks pass. Output file SHA256:f23acd26cf1774e2716d8ab1e457b930a3d2c2f32138d25be9bde98c62e21886.

Matching training-only bank placement has now completed in62.024s, touching1,645,758/2,000,000 pages. Bank quotas and every page's five-record occupancy are preserved. Under the identical1024-query validation candidate hash, geometric packing plus learned banks reaches21.327490us; SET plus the same bank algorithm reaches21.594635us. SET is0.267146us slower (paired normal95% CI[0.055668,0.478624]us), despite fewer senses. This result is not based on a weak striped-bank reference. The freeze-uncovered variant remains pending; no T2I SET test selection yet. Aggregate source:hyperpage_t2i_validation_summary.json.

Independent agent audit confirms the two bank-placement implementations use identical ordering, objective, ties and quotas; both actual maps preserve every original page, all2M physical slots and untouched-page identity. A10000-resample paired bootstrap gives regression CI[0.053571,0.477304]us. The increased critical-bank sense floor is0.268281us, essentially explaining the0.267146us mean regression. Across-query p99 is32.810667us for SET versus30.090667us for geometry; these are actual quantiles of query service, not averaged within-batch completion quantiles.15.82% of validation queries have fewer senses yet higher latency. Sources:bank_mapping_independent_audit.json and hyperpage_validation_diagnosis.json. This is a model-specific causal accounting, not hardware calibration or a general impossibility result.

On the same1024-query primary validation trace, ordinary SET with striped banks reduces senses791.4570→775.3643 but raises full-page service22.144615→22.720302us. Mean maximum bank load rises8.0693→8.2822. This is a real page-count improvement with a latency regression under the model, not a final method rejection: the identical training-only bank-placement control is now fitting for SET, and the freeze-uncovered SET variant remains active. Neither test selection nor test evaluation has been performed for these T2I SET variants. Remote evidence:t2i/hyperpage_{normal,geometry}_validation.json; training-only mapping adapter:baseline/bank_one_layout.py.
