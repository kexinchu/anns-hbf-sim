All representations are trained on the same 50,000 database vectors selected with seed20261117; no validation or test query vectors or labels train the representations. The six representations are 4/8/16-byte PQ (8-bit subquantizers) and 4/8/16-dimensional PCA quantized to one signed byte per coordinate. Projection scales use the database projection extrema. PCA mean, basis and scales are resident model state and count toward the memory ledger.

The raw PQ/PCA variants score both existing queue and current frontier in the same surrogate space. Comparing truncated PCA distances directly with exact known-queue distances would systematically favor unknown frontier nodes and is not used. For immediate-next-parent diagnostics only queue rank1 is eligible among known candidates, because the other known queue entries cannot beat it in exact search order. Prefetch policies may retain deeper queue entries for lead time.

The corrected variants pq4c/pq8c/pq16c add a per-code mean squared reconstruction residual, fitted on the same database training sample, to the ADC lookup table and compare new-frontier estimates to the already-known exact queue distances. This preserves information the search already computed. Additional model state is M×256×4 bytes (4/8/16 KiB), with no extra per-vector bytes. The identity motivating the correction is ||q-x||²=||q-c||²+||x-c||²+2(c-q)·(x-c). Ignoring the residual cross term is a population approximation, not an unbiased estimator conditional on a near-query frontier; the resulting correction is empirically conservative.

| Variant | Top1 next-parent accuracy | Top2 | Top4 |
|---|---:|---:|---:|
| Always known queue rank1 | 70.71% | — | — |
| PQ4, shared surrogate | 32.49% | 50.22% | 70.87% |
| PQ8, shared surrogate | 48.28% | 68.99% | 87.01% |
| PQ16, shared surrogate | 67.06% | 86.46% | 97.13% |
| PCA4, shared surrogate | 19.35% | 32.17% | 51.01% |
| PCA8, shared surrogate | 27.54% | 43.75% | 64.03% |
| PCA16, shared surrogate | 41.88% | 61.49% | 80.66% |
| PQ4 corrected, exact known queue | 71.30% | 79.23% | 87.78% |
| PQ8 corrected, exact known queue | 71.85% | 85.40% | 94.00% |
| PQ16 corrected, exact known queue | 75.28% | 91.63% | 98.50% |
| PQ4 training-query affine, exact known queue | 67.10% | 78.50% | 88.13% |
| PQ8 training-query affine, exact known queue | 69.90% | 85.65% | 94.59% |
| PQ16 training-query affine, exact known queue | 77.92% | 92.67% | 98.78% |

These are validation-only prediction diagnostics over 16,532 post-startup transitions, not latency measurements or fresh-test results. The earlier 69.63% known-parent figure included 256 startup transitions, where there is no current-frontier prediction to score. Ranking accuracy must not be substituted for prefetch usefulness: narrow prediction may lose the deeper lead time achieved by ordinary top8 prefetch.

One final bounded calibration control fits true squared L2 ≈ a×ADC+b×residual energy+c using 64 visited-vector pairs per query from the original4,096 training queries, total262,144 pairs. It consumes only12 more model bytes than the corrected variant and folds into the query LUT, so new-vector score lookup has the same cost. These are pq4t/pq8t/pq16t. Pair identities, coefficients and training RMSE are saved; neither validation nor fresh labels fit these coefficients. The training-query-conditioned residual coefficient is much smaller than1, confirming that database-only reconstruction energy is not an unbiased correction for near-query frontiers.

Gates retain known queue rank1 unless the best estimated new frontier score is below gate×known-score. Validation-only results: pq16t atgate1 reaches77.92% top1; pq16c atgate1.1 reaches78.16%; pq8t atgate0.9 reaches72.87%; pq4t atgate0.8 reaches71.39%. These gates are candidate settings for latency validation, not fresh-test-selected parameters. `gate_validation_diagnosis.json` records all tested gates0.8/0.9/1.0/1.1/1.2 and false-promotion counts.

The causal trace contains exact scores only for already-scored queue nodes. True current-frontier distances are held in separate `*_exact_frontier.json.gz` files solely as offline references for the resident-raw-vector baseline. A consumer must first establish upper-HBM, pinned-page, or current causal-cache residency before reading such an entry. These files must not be used as unfiltered predictor features. Only 234/16,532 transitions (1.415%) have a newly discovered next parent whose raw vector is in the common upper-node HBM set; train-selected pinned raw pages can add more legal early exact scoring.

Flat score archives use query-wave offsets, then per-wave queue/frontier offsets, and float32 score arrays. `*c` queue-score arrays are exact known distances; all other arrays use the corresponding surrogate. `surrogates.py` is the untimed NumPy reference. Actual scoring/control latency must come from the independently measured native implementation, not Python execution or these precomputed archives.

Fresh test query IDs exclude all 7,424 previously used query IDs and their vector contents. All1,024 new answers match native FAISS sets exactly, with recall@10=0.961035. Validation demands, prior candidate IDs, parents and compute counts match the earlier frozen trace. Model and trace hashes are preserved in the metadata JSON files.
