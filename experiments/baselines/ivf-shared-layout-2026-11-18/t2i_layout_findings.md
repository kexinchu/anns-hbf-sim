# T2I second-corpus layout validation

## Current strongest baseline after32768-query bank fitting

Training-only bank placement **does generalize on T2I**. Four new mapped controls were independently audited, evaluated on validation with800-byte records, and checked against native GPU validation candidates before the two trained winners were frozen and tested. Random mappings lost and were rejected. The current comparison is:

| Frozen setting | Geometry + trained banks | Query metric + trained banks | Incremental mean gain,95% paired CI |
|---|---:|---:|---:|
| Primary nprobe256/R1024 |20.919177us|20.606396us|0.312781us [0.127545,0.498017]|
| Companion nprobe128/R2048 |31.782625us|31.045521us|0.737104us [0.516028,0.958180]|

Ordinary geometry already obtains approximately0.996/0.957us from bank fitting; the query metric obtains1.007/1.038us. Thus most of the bank benefit belongs in the strong baseline. This is reduced bank imbalance, with unchanged page counts, rather than bank-cache reuse. The primary candidate recovers **1.957%–2.507%** of the full-output oracle improvement relative to the stronger bank baseline; partial-output recovery is **1.951%–2.353%**. Earlier striped-reference intervals below remain historical controls and are superseded for the main comparison.

The audit verified all10M vectors remain single-copy in2M full pages, page contents are unchanged by bank mapping, and global bank quotas are exact. Training touches97.58% of geometry pages and97.31% of query-metric pages. Every unseen page retains its original identity in the trained maps, and touched-bank quotas are preserved. Random controls deliberately permute all pages but retain global quotas. Mapping is trained atR1024; the R2048 companion is a transfer evaluation.

Evidence remains remote in `t2i/bank_maps_independent_audit.json`, `bank_native_validation_p256r1024.json`, `bank_native_validation_p128r2048.json`, `bank_frozen_selection.json`, `bank_test_p256r1024.json`, `bank_test_p128r2048.json`, and `bank_test_and_recovery.json`. Native validation correction recomputed exactly the few queries whose GPU candidate sets differed from CPU, reusing only deterministic identical-query replays. These results still model independent-query service; native batched service is a separate parent-owned experiment.

T2I10M uses200-dimensional fp32 vectors and inner-product search. Compact records occupy800 bytes, hence five vectors per4KiB page. All training and evaluation ran on cloudsys01. The official RaBitQ padded representation would differ; no direct transfer claim is made.

Training uses32768 independently sourced learning queries with all public-query contents excluded. Validation contains1024 distinct public queries. One frozen shared layout covers all10M vectors exactly once in2M full pages. Conditional query moments use the training query's top64 coarse lists, with global-moment shrinkage pseudocount64. Median training support per list is392 queries (range34–4735). The coarse partition is shared by PQ20 and PQ40; only qualifying PQ40 traces are evaluated here.

For inner product, expected squared score difference depends on E[qq^T], not covariance alone. The metric feature includes the mean projection and covariance square-root projection. Matched unscaled local-eigenbasis and global-PCA controls distinguish metric weighting from rotation. Ordinary recursive geometry uses the same capacity, split rule and tie rule.

| PQ40 search setting | Ordinary geometry pages | Local rotation pages | Query metric pages | Geometry full service | Local rotation full | Query metric full |
|---|---:|---:|---:|---:|---:|---:|
| nprobe128, R2048 |1480.622|1449.057|1444.379|33.17617|32.76784|32.71374|
| nprobe256, R1024 |791.457|775.371|776.545|22.14461|21.93162|21.88621|

Times are microseconds of modeled HBF service, tR2.72us,256 banks,16 channels,32 outstanding requests per channel. Query metric improves modeled validation service by1.39% and1.17%, respectively. The independent ordinary geometry implementation is essentially identical (at most0.0027us difference), so implementation precision does not explain these small gains. Global query PCA does not improve page counts; radial order is worse. Metric weighting has only a small advantage over local rotation, and page-count ordering does not always match latency ordering.

`layout_frozen_selection.json` on the remote host selects query_metric independently for both settings using validation mean full-output service and records all layout hashes. The primary single-query operating point is nprobe256/R1024; nprobe128/R2048 remains the batch-throughput companion. These operational choices use separate GPU profiling, not layout scores. Test evaluation was authorized after the freeze, with no further selection permitted. At the time of this note, test traces are being prepared; no test findings are claimed.

All reported candidates so far are CPU-PQ40 trace candidates. Native GPU output quality and candidate replay are separate checks. A public documentation assumption that M40/subdimension5 was unsupported was superseded by the data agent's actual installed-Faiss1.14.1 GPU run: the combination executes. The exact observed version and outputs should control the applicability claim.

## Frozen independent CPU-candidate test and primary oracle

Both frozen search operating points pass the independent quality check. Primary nprobe256/R1024 has recall0.962598 and fraction-at-least0.9 recall0.920898; the companion has0.970801 and0.939453. Strict and FP64 threshold metrics agree on this corpus.

| Setting | Geometry full service | Frozen metric full service | Local rotation ablation |
|---|---:|---:|---:|
| Primary nprobe256/R1024 |21.914833|21.613354|21.486812|
| Companion nprobe128/R2048 |32.739167|32.083531|32.114156|

The selected metric remains the reported candidate even though local rotation is better on the primary test. No selection is changed after test. Primary pages fall from780.540 to763.517; companion pages fall from1457.268 to1417.208. These repeat a small generalizing geometry benefit, without establishing a distinct gain from metric weighting.

For the primary operating point, a separate clairvoyant shared-layout witness uses the same test candidate sets. Two million strictly improving swaps retain all10M vectors once and exactly2M full pages. Its498.826 pages/query are subsequently assigned banks using test-informed balanced mapping with preserved capacity. Modeled service is8.444281us full-output and7.570263us partial-output. The relaxed lower bounds are4.938667us and4.853333us, respectively, from compulsory cold sensing plus output bandwidth; the private-layout page lower bound is205. No global optimum is proven.

The frozen metric recovers **1.776%–2.238%** of the full-output oracle improvement interval, and **1.778%–2.118%** for partial output. This comparison uses identical CPU-PQ40 test candidates, the striped ordinary geometry baseline and800-byte records. It must not be combined with different native GPU candidate sets or called measured end-to-end latency. Native GPU batch replay is owned by the parent agent.

Remote evidence: `t2i/layout_frozen_selection.json`, `layout_test_p256r1024.json`, `layout_test_p128r2048.json`, `oracle_layouts/testfit_shared_p256r1024.json`, `oracle_test_p256r1024.json`, and `oracle_recovery_primary.json`. The first oracle evaluation intentionally failed its checksum guard because the collaborator supplied an npy-container hash whereas the evaluator checks the array payload. The container hash was verified, both digests recorded, and unchanged data reevaluated. The failed log remains alongside the verified run.
