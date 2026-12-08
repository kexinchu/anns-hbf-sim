# Static execution-path crossover: experiment contract

Date: 2026-11-23. Target question: can additional raw-vector reads replace enough GPU quantized-search work to reverse the preferred execution path? No scheduler is implemented.

- GPU: cloudsys02 GPU 1, RTX A6000. No competing compute process observed before launch.
- Data: Text2Image10M, 10M x 200 FP32, inner product, 4096 unique queries from the existing audited query pool. This is an exploratory reused pool, not a newly held-out confirmation set.
- Quality: common minimum mean recall@10 0.99 and fraction of queries with recall@10 >=0.9 at least 0.98. Actual recalls are reported separately; they are not artificially made identical. Direct scanning has higher recall than the selected quantized competitor.
- Capacity: <=2 GiB managed serving allocations, including index, scratch, and staging. CUDA context/driver reservations are reported separately where measured. Raw CuPy pool cap 1600 MiB + Faiss scratch 256 MiB; PQ RMM pool cap 1900 MiB; RaBitQ RMM pool cap 1984 MiB. These are allocation budgets, not a certified 2 GiB process-wide high-water cap. Raw loading initially constructs a resident index, then drops both module references and frees the pool before serving measurements; load/build excluded for all paths.
- Host: raw FP32 vectors occupy 8 GB; raw path uses pinned list-packed storage, quantized rerank uses host row-major storage. The benchmark does not certify OS-wide RSS, disk, or CPU quotas. Same eight OpenBLAS threads requested; no encoding or arrival queue timing.
- Raw path: original IVF4096/nprobe256, existing CUTLASS cfg1 FP32 SIMT + official cuVS distributed top-k. Sixteen fixed groups of 256 lists, serial H2D then compute. All 8 GB are loaded per batch, including any unused lists. All selected candidates are scored; groups share the final top-k storage. No adaptive group ordering, read/compute overlap, cache across batches, or new scheduling policy.
- Quantized paths: existing independently trained cuVS IVF-PQ100 with FP16 LUT, nprobe256/512, R128 plus FP32 rerank; author IVF-RaBitQ 6-bit/nprobe512 and 4-bit/nprobe1024 QUANT4, R32 plus FP32 rerank, IP-to-L2 lifting as in the existing audited baseline. RMM pools added. Test feasible internal batches and permit sequential subbatching of a logical B2048. OOM configurations are excluded and retained in logs, not counted as slow runtimes.
- Warmup: first pass excluded, three timed passes over the same 4096-query pool. These are exploratory measurements, not production p99 or unseen-workload validation. Different path processes run sequentially, not simultaneously; this is not an alternating interleaved timing study.
- Correctness: raw bounded-memory answers must match the existing all-resident direct-scan top-10 sets for every query. All paths measured against the same ground truth.
- HBF: no HBF hardware used. For serial raw execution, conditional time is measured wall time minus measured H2D-copy event sum plus 8 GB/effective_bandwidth. This assumes noncopy execution remains unchanged. Effective bandwidth must include actual end-to-end delivery limits; it is not advertised link rate. Sense/bank conflicts, ingress memory contention, HBF-controller overhead and GPU architectural changes are uncalibrated.
- Conservative comparison: quantized producer time alone is used, giving all raw rerank, retrieval, and final rerank work zero cost. This is an optimistic reference for the measured implementation, not a universal algorithmic lower bound. In particular, it does not rule out a different compressed GEMM implementation.

Sources:
- GPU IVF-RaBitQ: https://arxiv.org/html/2602.23999v1 , sections 3.3.3-3.4.2.
- RUMMY: https://www.usenix.org/conference/nsdi24/presentation/zhang-zili-pipelining . Cross-query data reuse and reordered pipeline are prior art.
- AMG artifact: https://zenodo.org/records/21523619 . GEMM reformulation and varying interconnect bandwidth are already investigated; artifact metadata alone does not establish its coverage of our quantized-vs-raw comparison.

Do not interpret a crossover against the tested paths as proof of HBF-specific novelty. A decode-once-per-list compressed-code to GEMM path, newer GPU-native quantized implementations, other datasets and realistic cache/load conditions remain untested competitors and boundaries.
