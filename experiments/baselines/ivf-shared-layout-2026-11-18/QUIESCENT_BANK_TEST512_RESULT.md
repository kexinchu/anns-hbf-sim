# Frozen-prefix quiescent512 result

Authorized CPU-only replay completed in10.42s,57,160KiB peak RSS, exit0. The initial test state came from the fixed384-query development R50k prefix; test queries then followed their frozen order. Every test query's R20/50/100k counterfactuals shared the same initial state, with only reference R50k advancing the prefix. There was no fitting, GPU work or use of quality-label fields.

Unlike the development64 result, the independent result is **tiny positive, not exactly zero**.

| R | Queries with initial hits /512 | Total saved senses | Mean model latency saving us | Maximum saving us |
|---|---:|---:|---:|---:|
|20k|5|83|0.0053125|2.720000|
|50k|5|170|0.00095833|0.490667|
|100k|5|221|0.00002083|0.010667|

Only query6173 changes response completion time. It has70/153/201 initial hits across the three R values, but the rest of each request's critical work sharply limits the completion benefit. The other hit-bearing queries save sense work without changing completion time.

Mean per-query range of state-induced action-cost changes is0.00529167us, approximately5.29ns; maximum2.709333us. This is an optimistic free-state cost perturbation under the declared model, not an implemented state-policy gain. Any practical state acquisition/prediction overhead is still unmeasured and must be charged. Do not preserve the earlier exact-zero claim for this test, or conflate the retained-tag result with the separate loaded two-query result.

Model limitations remain: two FIFO bank tags, initial-hit-first request policy, full4096B transfers, no outstanding background at each target, and no same-budget GPU retained-page-cache comparison. It is a conditional model of recorded query order, not measured HBF hardware or natural application arrival behavior.

Bindings: test audit `f9423309845adee22ac066b04cd63e19fdbaa4adc72e36b5f38afcdead94f02c`; replay freeze `c060508413fdeb5f19d311c419d029861e9f9517a1b4932ca09cb05cbcef44a7`; complete `b5e71ccb34bd8fe2487f16944c0a76e7977dafd8bffba2d4a78eabf7abeea5d1`; driver `dd7754d480cd7dea7d498e151a9a14840fa413a812ee6f4f28d5d461cd8845f3`. Remote `resident6/quiescent_bank_test512_v1/`; local `quiescent_bank_test512_compact.json`.
