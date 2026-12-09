# Real BIGANN fixed-R distance shapes

All 1024 real candidate sets have R=20000, D=128. IDs are decoded original uint32 IDs; trace positions are not IDs. Batches are consecutive rid groups, not an assertion that these queries were simultaneously live in the original service.

|B|Groups|Mean candidate union|ID occurrence reuse|Page occurrence reuse|Dense-union extra-work multiplier|Useful fraction of dense pairs|
|---:|---:|---:|---:|---:|---:|---:|
|1|1024|20000.0|0.0000%|0.0000%|1.0000x|100.0000%|
|8|128|159985.3|0.0092%|0.1448%|7.9993x|12.5012%|
|32|32|639579.4|0.0657%|0.5552%|31.9790x|3.1271%|
|128|8|2555965.8|0.1576%|2.2143%|127.7983x|0.7825%|

Reuse counts are defined separately: duplicate occurrences = sum of per-query set sizes minus union size; pairwise intersection sums count a vector/page shared by k queries k(k−1)/2 times. All-query intersection and multiplicity are retained per batch. A shared page does not imply a shared candidate ID.

Dense union means computing every query against every unique candidate in its batch, followed by a membership mask preserving each query's original 20000 candidates. Required pairs=B×20000; dense pairs=B×union IDs. Extra pairs are not valid extra ANN candidates and cannot be included in top10. Query-to-ID membership must be retained or reconstructed.

Tile geometries enumerate M=16/32/64, N=16/32/64/128, K=32 (D=128 requires no K padding). Dense-union useful efficiency includes both membership sparsity and edge padding. Per-query GEMM geometry assumes one [1,128]×[128,20000] problem per query and pads M to the indicated tile; actual grouped kernels may use a different mapping. These arithmetic fractions are not roofline predictions, measured tensor-core utilization, or proof that GEMM loses. Dedicated kernels may avoid these padded computations.

Split for GPU-kernel experiments: rows[0:128] tuning; rows[128:256] initial confirmation; rows[256:1024] additional confirmation. These separate kernel tuning and confirmation, but all underlying ANN quality queries were already exposed in prior experiments.

Files: vectors.npy uint8[1024,20000,128], ids.npy uint32[1024,20000], queries.npy uint8[1024,128], qids.npy int64[1024]. Candidate order is original trace order. Full CPU integer distance/top10 parity and 16 original-record spot checks per query were required before manifest complete=true.
