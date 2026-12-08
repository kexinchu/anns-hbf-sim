# HNSW causal scope check

No new matched HNSW experiment has been produced for the current 1B/8GB IVF producer pipeline. This is not an absence of historical HNSW evidence: the repository contains SIFT1M causal traces, shared-layout diagnostics and substantial prefetch/oracle experiments. The current IVF rejection does not close that historical future-target oracle residual, nor can IVF hit rates, sense counts or recovery be transferred to it.

There are two distinct dependencies. When adjacency resides in HBF, its return can expose previously unknown neighbor IDs. But the historical SIFT1M experiment stores adjacency in HBM: its relevant edge is the return of current-frontier distances, which can introduce a new winning node into the expansion queue and change the next demanded frontier. Reading more resident adjacency exposes a larger causal address pool without revealing which node's not-yet-computed distance will win. Thus residency removes an adjacency-I/O dependency, not every ranking-information dependency.

Draining returned records and adjacency into charged HBM removes the need to keep those bytes in the bank cache. It does not reveal uncomputed distances or an unread adjacency list. First useful accesses can therefore remain causally late. The IVF fixed-R monotonic retention proof does not automatically describe HNSW's expansion queue, visited-state lifetime, termination rule and changing set of eligible unexpanded nodes.

## Recovered historical evidence

[`TRACE_SCHEMA.md`](../hnsw-prefetch/TRACE_SCHEMA.md) documents causal SIFT1M snapshots checked against native FAISS answers: current frontier is marked visited before the snapshot, and current distances are withheld. [`DIAGNOSIS.md`](../hnsw-prefetch/DIAGNOSIS.md) reports that expanding the old queue from top1 to top8 does not improve next-parent coverage when the next winner comes from newly returned distances. Its two-hop resident-adjacency pool nearly covers the next frontier but contains many irrelevant pages; address coverage is not a hit-rate or deployable-cost result.

[`ORACLE_RESULTS.md`](../hnsw-prefetch/ORACLE_RESULTS.md) contains independent1024-query fixed-layout holdout replay: Gorder top8-restricted/two-hop/full-future witnesses are 105.1423/82.3753/52.7416 microseconds of modeled I/O critical path, under their stated common resources. These are feasible future-informed schedules, not optimality certificates or measured hardware E2E.

The later [`FINAL_ANALYSIS.md`](../hnsw-prefetch-oracle-stop-results/FINAL_ANALYSIS.md) explicitly declines to stop the entire predictive-prefetch direction. Retuned instantaneous-free PQ does not establish the required high-concurrency gain, while true-future target witnesses retain approximately18–23% modeled throughput improvement under the stated physical budgets. [`COVERAGE_RETUNED.md`](../hnsw-prefetch-oracle-stop-results/coverage_retuned/COVERAGE_RETUNED.md) reports only a64-query coverage diagnostic: two-wave cold-page logical coverage is41.73%/41.18%, not a full-population physical hit rate. These results distinguish target coverage from scoring cost and timing. They use SIFT1M, a specific event engine and measured A6000 primitives; controls remain partly idealized and historical query exposure is disclosed. They do not qualify a current1B deployment.

`hnsw-layout-diagnosis/cohort_oracle.json` also records a fixed256-query cohort-specialization experiment with an infinite-retention relaxation. It is further evidence that previous HNSW work exists, not a shared-population optimum or a quantity to combine with current IVF oracle results. This recovery involved artifact reads only, with no reruns or new arithmetic.

## Strong compatible prior already covers the obvious responses

[Starling §4–5](https://arxiv.org/html/2401.02116v1) provides graph-locality layout, in-memory navigation, use of useful vertices in a fetched block, PQ-based access decisions and I/O/computation pipelining. A proposal to colocate neighboring nodes, exploit a page's other vertices, or issue the next read before finishing all local computation must compare against that composition.

[HyperPage](https://arxiv.org/abs/2611.16149) explicitly learns graph page layouts from traversal logs. A training-query grouping idea is therefore not automatically new in HNSW; its candidate universe and training information differ from our IVF experiment and require a separate matched evaluation.

[LAANN §4.2–4.3](https://arxiv.org/html/2606.02784v1) uses cached candidates to improve upcoming I/O decisions and prioritizes work during I/O waits. Claims based only on look-ahead, useful speculative expansion, or hiding reranking behind search are already covered at the mechanism level.

## What a real residual would have to show

A new mechanism claim must identify an actual critical first-touch dependence on adjacency or unresolved distances after the strongest compatible ordinary composition is included within one budget. The historical future-target witnesses keep that question open; they do not already answer it with a deployable rule. Distinguish (a) an unavoidable information dependency of the frozen search contract, (b) ordinary beam/cache/layout tuning, and (c) an implementable change with independently qualified recall. A future traversal/layout oracle cannot supply that rule for free.

Changing the graph, maintaining extra resident navigation/adjacency, or speculative multi-hop reads could change that dependency; each charges memory, extra I/O, compute and changed search semantics. The recovered experiments do not establish a deployable winning mechanism, but their future-target residual is not refuted by the current IVF results. Neither a generic sequential-graph argument nor a negative IVF layout result can settle HNSW.

This check used existing source reasoning and already consulted primary literature only. No HNSW experiment, model number, new prototype or direction commitment was introduced.
