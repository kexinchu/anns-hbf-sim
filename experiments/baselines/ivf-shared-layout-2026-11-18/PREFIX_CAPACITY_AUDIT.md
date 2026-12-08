# Published prefix capacity boundary

Pinned RaBitQ-SSD source d789340e65be58806c502ddd1be6c19c9dc4805f uses `BatchDataMap<float>` with one binary bit per memory dimension plus three FP32 factors per record (`f_add`, `f_rescale`, `f_error`). Its constructor requires a positive memory dimension divisible by64; zero requests the full padded dimension. The estimator uses all three factors, including `f_error` for its lower bound.

Consequently the supported64-dimensional prefix alone needs20 bytes/vector before IDs, routing, padding and scratch. Full128-dimensional prefix needs28 bytes/vector. Removing explicit resident IDs does not make either fully resident in the measured approximately8GB GPU budget for1B vectors. These are source-derived storage lower bounds for this implementation, not measured device allocations and not an impossibility claim about all RaBitQ representations.

This distinction matters for the strongest compatible comparison: the published complete resident-prefix implementation cannot be assigned free GPU residency. Stream its prefix/refinement data or explicitly account for a redesigned compressed metadata format and revalidate its quality/bounds. Half-precision factors, page-shared factors, omitted bound factors and unsupported32-dimensional kernels are changes requiring evidence; none is silently assumed here.

Resident4B/6B PQ, dense external stronger-code streaming and a resident weak-code→external refinement cascade remain feasible comparators. Actual full4GB and6GB code residency has now been measured on kexin-server. That does not by itself establish a quality-matched latency winner, nor exempt streaming implementations from capacity accounting.

Source locations: `rabitqlib/quantization/data_layout.hpp`, `BatchDataMap::data_bytes`; `rabitqlib/index/ivf/ivf_ssd_boundary_qd_ms_common.tpp`, dimension validation around lines780–790 and bound formation around lines2900–2910. Source: [pinned author repository](https://github.com/VectorDB-NTU/RaBitQ-SSD/tree/d789340e65be58806c502ddd1be6c19c9dc4805f).
