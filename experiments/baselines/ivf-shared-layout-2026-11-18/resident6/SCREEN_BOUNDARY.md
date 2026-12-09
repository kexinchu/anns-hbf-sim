# Stronger-code screen: evidence boundary

All experiments ran on kexin-server; this directory archives scripts and results.

The frozen billion-vector IMI partition routes 317 cells per query. The existing residual PQ8x4 uses four bytes per vector. A query-free, disjoint base training sample trained PQ8x6 (six bytes), with a retrained PQ8x4 control using the same sample. The first screen encoded the complete routed candidate universe on the CPU, rather than evaluating six-byte codes only within a weak shortlist.

The 128-query validation chose PQ8x6 with R=20,000; R=10,000 failed the 0.95 recall target. A separate 128-query confirmation returned recall 0.952344 for six-byte R20k, 0.945313 for original four-byte R50k, and 0.949219 for retrained four-byte R50k. These public queries appeared in earlier benchmarks. This is neither strong statistical confirmation nor a matched-quality latency comparison. An independently prevalidated four-byte R60k baseline must be included in subsequent evaluation.

For four actual confirmation queries, exact GPU ADC/radix selection generated saved raw addresses. Physical records occupy 132 bytes and can cross 4KiB pages. The page model preserves these addresses and uses 256 banks, 16 channels at 24GB/s each, two cache-buffer slots, and 32 outstanding credits. It does not create per-query layouts. Unique, nonoverlapping selected records were checked remotely.

The following totals add independently measured GPU ADC/selection and raw-distance/top10 compute to modeled cold HBF service at tR=2.72us. They exclude common routing/host costs and do not add PCIe transfer to HBF transfer. They are serial phase compositions, not measured end-to-end HBF latency.

| Query | Four-byte R50k (us) | Six-byte R20k (us) | Six-byte saving (us) |
|---|---:|---:|---:|
| 2817 | 653.547 | 647.008 | 6.539 |
| 5097 | 444.107 | 451.947 | -7.840 |
| 6824 | 615.595 | 599.467 | 16.128 |
| 6215 | 832.651 | 845.419 | -12.768 |

The traffic reduction does not establish a robust latency win. Higher code scan/decode/LUT cost offsets much of the saved HBF and raw refinement service. Four diagnostic queries cannot establish a workload-level distribution. Four-byte R50k misses the confirmation quality threshold, so the table diagnoses a tradeoff rather than proves a matched-quality result.

A full six-byte code build is now authorized and running on kexin-server using six CPU threads. The 10,240-cell cost probe encoded 8,744,395 vectors in 13.282 seconds, predicting roughly 25 minutes for one billion vectors. Outputs total six GB, preserve original cell order and implicit local identities, and have resumable progress plus a separate atomic completion marker. Full code storage does not imply GPU residency has been instantiated. The next gate is full 2,000-query validation with native cost, then frozen parameters and 1,024-query confirmation; no retuning on the inspected confirmation queries.

## Subsequent full-corpus evidence

The one-billion-vector code build completed in 1,351.037 seconds. Independent verification checked 256 random cells containing 225,054 vectors against freshly encoded codes, verified source immutability, and hashed both complete output files. The six GB files are valid; the builder retains its Faiss PQ owner.

An independent audit then found a temporary-object lifetime bug in the first full-code CPU validator and early full-resident GPU prototype: accessing `.centroids` through a temporary Faiss PQ object could leave a dangling SWIG view. Five of ten diagnostic loads differed in eight floats. All 354 completed rows from the first CPU validation run were preserved under `INVALID_pq_lifetime` and excluded. A separate failing query had fewer routed candidates than the requested W=200,000; selection now takes `min(requested, available)` and records actual counts. A clean 2,000-query run uses a canonical NumPy codebook verified against two retained-owner loads and the independent centroid hash. The build and earlier query-local models retained their PQ owners and were unaffected.

The corrected full-resident GPU v6 prototype now scans actual global four/six GB code arrays, avoiding the earlier query-local prepacking. Its four diagnostic queries use the prevalidated four-byte R60k baseline. Actual GPU selected addresses give the following **ADC/selection plus modeled HBF prefix** savings for six-byte R20k at tR=2.72us/full-page output: 69.579, 29.536, 72.384, and 85.952us for queries 2817, 5097, 6824, and 6215. Raw refinement compute is not included in these savings. This supersedes the earlier query-local R50k table as the relevant stronger-baseline diagnostic; broad matched-quality validation and final confirmation remain pending.

## Completed validation and qualified cost screen

Clean validation is complete for all 2,000 queries, with canonical codebook hashes and independent audits. The declared joint point gate requires mean strict ground-truth-ID recall >=0.95 and at least 90% of queries attaining recall >=0.9. Four-byte R60k and six-byte R20k fail the second condition, so their latency diagnostics cannot establish a joint-quality comparison.

The measured grid contains qualifying points four-byte R200k (mean recall 0.9595; fraction 0.902) and six-byte R50k (0.95875; 0.9005). The fraction margins are thin: 95% Wilson binomial intervals are [0.88819, 0.91427] and [0.88660, 0.91286]. The paired fraction difference is -0.0015, with bootstrap interval [-0.0040, +0.0005]. These are validation point passes, not population guarantees; the point gate was not changed to a confidence-interval gate.

On the predeclared 16-query validation cost sample, actual full-resident GPU-selected addresses yield 34,056.31 versus 18,054.31 raw pages per query. At tR=2.72us with full-page output, **GPU ADC/selection plus modeled HBF raw service** decreases from 878.734 to 732.969us (16.588%), with six-byte winning all 16 diagnostic prefixes. GPU time rises by 29.072us; modeled HBF time drops from 407.812 to 232.975us. Raw compute, coarse routing, and host preparation are excluded. This remains a conditional phase prefix, not measured end-to-end HBF latency or confirmation quality.

Fresh confirmation remains closed until the actual native serving path, memory-bounded selection, and original-ID raw-distance tie contract are frozen. Nested and eight-byte baselines are outside this four/six-byte family comparison. No global-best claim is supported.
