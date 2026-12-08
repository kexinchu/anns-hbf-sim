# Budget-limited streamed-code hypothesis: critical review

A valid next experiment is whether fetching stronger compressed codes for selected IVF lists beats an HBM-resident weak code followed by many raw-vector reads. That is not yet a new mechanism: the strongest comparison must already combine disk-backed compressed inverted lists, GPU list scanning/top-k, asynchronous fetching and exact raw reranking.

## Relevant existing components

- [Faiss inverted-list interfaces](https://github.com/facebookresearch/faiss/wiki/Inverted-list-objects-and-scanners) support disk-backed code lists and list prefetch. Combining this storage interface with GPU scanning is an engineering baseline, even though that documentation does not claim an integrated HBF implementation.
- [RaBitQ-SSD](https://arxiv.org/html/2610.02652) already splits resident prefixes from external refinement codes and pipelines bound-based candidate page admission. Include sparse refinement and full-list streaming, rather than comparing streaming only with raw fetching.
- [HAVEN](https://arxiv.org/html/2603.01175) places raw data and reranking at HBF while keeping PQ work in HBM. An HBF code scan extension is a strong compatibility baseline; simply moving codes to HBF does not establish a distinct systems principle.
- [InSituANN](https://arxiv.org/html/2608.08751) scans resident residual-PQ on GPU and exact vectors in CPU memory; its compact-code layout, GPU-generated list work descriptors and pipeline are relevant implementation precedents. It does not establish that all codes fit an8GB budget.
- [FlashANNS](https://arxiv.org/html/2507.10070) and [GPipeANN](https://github.com/ruc-system/GPipeANN) are relevant asynchronous GPU-storage systems, but their graph traversal and resident PQ are not the most direct full-list streaming baseline.

## Do not manufacture the memory boundary

[Faiss GPU documentation](https://github.com/facebookresearch/faiss/wiki/Faiss-on-the-GPU) supports CPU-resident IDs and IVF list+offset identifiers. Charge only necessary resident identifiers; physically list-ordered records can defer original-ID mapping until results are produced. Count actual code bytes, norms, centroids, scratch buffers, lists and staging memory. Distinguish8GB from8GiB. A budget shared with a colocated model is plausible, but specify it and compare all methods at that same available budget.

## Required matched experiment

Let S be the actual number of vectors in selected lists, m the strong code bytes/vector, and Rw/Rs the weak/strong rerank counts at the same recall. Compare measured kernels plus page service for (1) resident weak code to raw, (2) resident prefix to sparse refinement pages to raw, (3) streamed strong-code lists to raw, and (4) near-storage code scoring if the design assumes that compute. Include fixed and generic adaptive access-path selection as baselines. No method may obtain free per-page decisions, free HBM workspaces, or uncharged ID translation.

Preserve the actual IVF partitioning when measuring S and R. Scaling10M to1B while retaining4096 lists and64 probes implies roughly15.6M scanned records:24-byte code streaming is about375MB. Under the current256-bank/tR2.72us/384GB/s model, its aggregate bandwidth and sense bounds approach1ms. Conversely1M lists produce far fewer probed records, but also change routing cost, recall and weak-code rerank demand. Combining the latter's code traffic with the former's large rerank count would manufacture a crossover. These are illustrative arithmetic checks, not measured billion-scale results.

## What could remain

A meaningful residual would be a demonstrated case where neither tuned whole-list streaming nor tuned sparse refinement nor their ordinary density-based switch works well, because code pages, raw pages and scoring stages compete under the same bounded HBM/bank resources and adaptive thresholds. The design must expose that conflict with release/admission/cancellation timestamps and then resolve it at realistic controller cost. If conventional coalescing, double buffering and page-density access-path selection remove the gap, retain the measured capacity/performance boundary but do not label it an OSDI-level new design.

## Adaptive admission is an existing strong baseline

[PipeANN, OSDI25, Sections4.2–4.3](https://www.usenix.org/system/files/osdi25-guo.pdf) directly addresses the width-versus-wasted-I/O tradeoff. It changes pipeline width using search progress and observed waste; when several completions arrive together, it alternates exploration and single-request admission instead of immediately refilling the whole window. This allows more recent search information to inform admission. Both a validation-profiled progress-to-width schedule and the dynamic policy belong in the strongest comparison. A U-shaped latency curve across fixed queue depths alone does not establish a new scheduling mechanism. Adapting this to IVF needs appropriate progress/survival estimates, with controller overhead charged at HBF timescales.
