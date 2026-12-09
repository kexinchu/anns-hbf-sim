# Remote matched-budget HNSW prefetch results

Host: cloudsys01.engr.uconn.edu; artifacts: /home/kec23008/hbf-pq-prefetch-remote/hnsw-cheap-prefetch.

All values combine measured remote A6000 GPU component costs with modeled HBF I/O. These are not measured HBF end-to-end latencies. Common exact-vector work is charged, cached early work credited, graph controller idealized equally. Query preparation is charged once at its first active approximate wave and overlaps only issued I/O.


Dataset and training: SIFT1M, 1,000,000 128-dimensional FP32 vectors; HNSW M=16, efSearch=64, k=10. Codebooks/PCA are fit on 50,000 database vectors. PQ-t calibration uses only the original 4,096 training queries (64 visited-vector pairs per query); train-hot page maps use those training queries. Validation uses 256 queries (32-query screens), followed by a content-disjoint 1,024-query fresh test excluding 8,448 previously used IDs and a duplicate-content alias. Fresh recall@10 is 0.959863; trace answers agree with native FAISS on all fresh queries. Prefetch changes timing only, preserving the exact search trace.

HBF model: 4,096-byte pages containing eight vectors; 256 banks, 16 channels, two FIFO page-buffer slots per bank, 32 credits per channel; sense=2.72 us, channel throughput=24,000 bytes/us. Bank hit avoids sense but still transfers a complete page (0.170667 us absent contention). Requests are nonpreemptive and share finite queues/credits; wrong speculative reads are drained and charged. Result latency and trailing drain are separate. Main incremental memory pools are 8/16/32 MiB at query concurrency one.

| Layout | Pool MiB | Method | Latency us | Saved vs strong ordinary | 95% paired CI us | Two-hop residual captured |
|---|---:|---|---:|---:|---|---:|
| gorder | 8 | ordinary (hybrid) | 159.92 | 0.00% | [0.00, 0.00] | 0.0% |
| gorder | 8 | cached_exact (hybrid) | 322.84 | -101.88% | [-164.03, -161.73] | -336.2% |
| gorder | 8 | pq4t (non-ready top-k / ready queue8) | 164.71 | -2.99% | [-5.15, -4.38] | -9.9% |
| gorder | 8 | pca4 (non-ready top-k / ready queue8) | 180.70 | -12.99% | [-21.88, -19.78] | -42.9% |
| gorder | 16 | ordinary (hybrid) | 159.25 | 0.00% | [0.00, 0.00] | 0.0% |
| gorder | 16 | cached_exact (hybrid) | 322.84 | -102.73% | [-164.69, -162.42] | -339.7% |
| gorder | 16 | pq8t (non-ready top-k / ready queue8) | 159.36 | -0.07% | [-0.45, 0.26] | -0.2% |
| gorder | 16 | pca8 (non-ready top-k / ready queue8) | 170.86 | -7.29% | [-12.15, -11.04] | -24.1% |
| gorder | 32 | ordinary (hybrid) | 158.56 | 0.00% | [0.00, 0.00] | 0.0% |
| gorder | 32 | cached_exact (hybrid) | 322.84 | -103.61% | [-165.40, -163.14] | -343.9% |
| gorder | 32 | pq8t (non-ready top-k / ready queue8) | 158.39 | 0.11% | [-0.19, 0.56] | 0.4% |
| gorder | 32 | pca16 (non-ready top-k / ready queue8) | 167.08 | -5.38% | [-9.00, -8.02] | -17.8% |
| porder | 8 | ordinary (hybrid) | 160.91 | 0.00% | [0.00, 0.00] | 0.0% |
| porder | 8 | cached_exact (hybrid) | 323.62 | -101.11% | [-163.80, -161.54] | -333.9% |
| porder | 8 | pq4t (non-ready top-k / ready queue8) | 166.01 | -3.16% | [-5.49, -4.68] | -10.4% |
| porder | 8 | pca4 (non-ready top-k / ready queue8) | 182.18 | -13.21% | [-22.31, -20.23] | -43.6% |
| porder | 16 | ordinary (hybrid) | 160.19 | 0.00% | [0.00, 0.00] | 0.0% |
| porder | 16 | cached_exact (hybrid) | 323.65 | -102.04% | [-164.56, -162.32] | -335.9% |
| porder | 16 | pq8t (non-ready top-k / ready queue8) | 160.17 | 0.01% | [-0.35, 0.40] | 0.0% |
| porder | 16 | pca8 (non-ready top-k / ready queue8) | 171.91 | -7.32% | [-12.30, -11.14] | -24.1% |
| porder | 32 | ordinary (hybrid) | 159.55 | 0.00% | [0.00, 0.00] | 0.0% |
| porder | 32 | cached_exact (hybrid) | 323.62 | -102.83% | [-165.17, -162.95] | -339.0% |
| porder | 32 | pq8t (non-ready top-k / ready queue8) | 159.22 | 0.21% | [-0.03, 0.71] | 0.7% |
| porder | 32 | pca16 (non-ready top-k / ready queue8) | 167.90 | -5.23% | [-8.83, -7.87] | -17.3% |

Strong ordinary is selected between ordinary and resident-exact prefetch on validation, not chosen using test latency. PQ/PCA variant, memory allocation, pin fraction and request window are frozen before the new 1024-query test set. Negative savings are retained.

All selected PQ/PCA policies switch between top-k predicted-parent prefetch on a non-ready frontier and ordinary queue8 prefetch when all frontier raw vectors are already resident; they are not pure standalone-only policies. The clairvoyant reference knows future use only among already exposed current queue/frontier neighbor pages, with the same finite banks, buffers, channel credits and total memory budget. It can prefetch before required resident exact work and credit that work later. Its heuristic schedule is achievable but is not proof of a global optimum; the reference also may imitate the strong baseline. Capture is (baseline - predictor)/(baseline - oracle), undefined for a nonpositive denominator; failure to find a better oracle schedule does not establish zero remaining headroom.

Codes and model assets are persistently resident; train-selected raw pinned pages are warm. The dynamic LRU starts cold each query. Startup code/model/pinned-page bytes are reported separately, never silently amortized. Query concurrency is one. Logical HBM capacity is modeled; the measured A6000 uses GDDR6.

Asset audit: calibrated PQ score archives already contain the exact old queue-min scores; 16216 validation queue waves matched exactly and explicit replacement changed no per-query latency. Raw PQ/PCA use consistent surrogate scores. Scheduling limit: the hybrid branch delays known-queue prefetch until scoring finishes. Post-freeze cached-ready and two-phase validation diagnostics do not alter the primary held-out selection. Consequently these results bound the evidence for this implementation, not the possible benefit of every cheap predictor.
