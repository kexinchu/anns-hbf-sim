# Nonresident stronger PQ: missing conventional baseline

Read-only screen; no 16-byte codebook training, corpus encoding, quality tuning or experiment is authorized or executed here.

Resident 8-byte codes fitting the device does not establish that streaming stronger codes from HBF is slower. A conventional alternative keeps coarse metadata and codebooks resident, reads the already-routed lists of stronger codes into bounded reusable tiles, scans them with ADC, maintains topR, then fetches a smaller exact-rerank set. The routed lists are known before candidate selection, so ordinary code prefetch and transfer/compute overlap are legal without future-query knowledge. Whether the additional code traffic is repaid by fewer raw requests remains unmeasured for this workload.

## Primary precedents

Faiss already supports variable-size IVF-PQ representations and an additional PQ refinement stage through `IndexIVFPQR`, with separate first-stage and refinement codebooks. This establishes the compression-versus-refinement tradeoff and multistage approximate ranking as conventional components; it does not make a specific 16-byte representation equivalent to our frozen 8-byte codec. [Faiss IVFPQR documentation](https://faiss.ai/cpp_api/struct/structfaiss_1_1IndexIVFPQR.html)

Faiss's out-of-core IVF format stores list codes and IDs in a separate memory-mapped file, with list offsets resident. Its IVF search explicitly invokes list prefetch after coarse routing and before scanning; `OnDiskInvertedLists` supplies threaded prefetch. Thus nonresident list storage and early known-list reads are existing baseline mechanisms, although this CPU implementation is not an HBF/GPU performance measurement. [On-disk IVF documentation](https://github.com/facebookresearch/faiss/wiki/Indexes-that-do-not-fit-in-RAM), [IVF search source](https://github.com/facebookresearch/faiss/blob/main/faiss/IndexIVF.cpp), [on-disk prefetch source](https://github.com/facebookresearch/faiss/blob/main/faiss/invlists/OnDiskInvertedLists.cpp)

HAVEN keeps coarse probing and IVF-PQ scanning on GPU/HBM while placing raw-vector reranking near HBF. It therefore supports the current placement as a prior design, but does not establish that offloading stronger PQ lists is inferior. Its near-storage distance/topk hardware cannot be imported as free work into a GPU-scanning comparator. [HAVEN §3.1](https://arxiv.org/html/2603.01175v1)

Proxima combines PQ-guided graph traversal, accurate reranking and dynamic-list early termination with near-storage computation. It is relevant prior for approximate/exact filtering and compute placement, not direct evidence for the performance of dense IVF code-list streaming or our fixed IMI routing. Do not conflate the graph accelerator with a tested 16-byte IVF implementation. [Proxima §III–IV](https://arxiv.org/html/2312.04257v2)

## Strong compatible comparison and evidence limits

The comparison must hold the coarse partition/routed candidate universe and recall gate fixed initially. Stronger codes require their own validation-selected rerank width and native candidate-quality qualification; lower reconstruction error alone does not guarantee the required nearest-neighbor recall. Keep direct dense stronger-code scanning separate from weak-resident shortlist plus refinement: the latter may omit candidates before the stronger representation can help. An additive residual refinement code is also not interchangeable with an independently trained longer PQ code.

Charge actual list/code page boundaries, 4 KiB senses, selected output granularity, command credits, receive buffers, code staging, LUT/ADC/topR work, raw-response staging and exact rerank. No free per-vector resident ID map is available. Dense code streams may fill pages efficiently but can still impose substantial sense and command traffic; larger lookup work and pipeline startup/tail must be measured. Overlap requires a concrete bounded schedule sharing the same link and bank resources, not a scalar maximum of independently timed stages.

Current conclusion: this is an uncovered **baseline comparison**, not an uncovered mechanism. Choosing precision and placement, prefetching known lists, tiling ADC and reducing exact rerank are covered conventional components. No concrete residual beyond their strongest compatible composition has been demonstrated. Preserve the possibility that this baseline changes the best operating point; do not turn the missing test into a new novelty claim or build commitment.
