# Precision, layout and address memory: system contribution screen

Status: primary-literature and source review only. No experiment, fit or local numerical analysis. The B/C/J fit is a separate live job owned by the data agent; no outcome from it is assumed here.

**Assessment:** spending memory saved by lower-precision codes on a better physical layout is a feasible allocation hypothesis, but currently an ordinary system-composition question, not a distinct mechanism. It must beat the compatible alternatives for those same bytes, including a zero-map geometric layout and refinement codes. The two-billion-byte nominal code difference does not make an arbitrary four-billion-byte record map fit.

## What the current evidence actually says

The completed ordinary64 custom measurements in `CURRENT_RUN.md` bind the same64 queries to their actual6B/R50k and8B/R20k candidate sets:

| Component, same64 cohort | 6B/R50k | 8B/R20k |
|---|---:|---:|
| Mean of per-query median producer wall, us | 714.384 | 787.409 |
| Mean legacy full-page modeled raw service, us | 238.493 | 151.004 |
| Conditional serial producer-plus-modeled-service mean, us | 952.877 | 938.413 |
| Sample mean strict recall | .965625 | .9640625 |

These are component measurements and a conditional prefix, not measured end-to-end time. They exclude routing, descriptor generation, physical transport, exact scoring and final output. The producer/raw tradeoff is real in this sample; a lower raw count is not automatically a faster producer. Both configurations must retain their actual per-query candidate order, tie behavior and qualified quality contract when any new memory allocation changes arena size or full/tiled dispatch.

`STRUCTURAL_LAYOUT_1B_CONTROL.md` separately reports a16-query virtual co-ordering diagnostic:6B mean modeled raw service232.975→189.486us, with all native score-array hash gates and final top10 parity checks passing. It is evidence that ordinary geometric packing is missing from the1B reference. It is **not** a measured rewritten-index GPU time. Do not subtract its16-query saving from either64-query producer or conditional prefix above; no combined benefit was measured.

## Primary coverage and limits

| Prior/control | What it already covers | Important limit for this workload |
|---|---|---|
| [Faiss IVFPQR](https://faiss.ai/cpp_api/struct/structfaiss_1_1IndexIVFPQR.html), [index-memory specification](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes) | Additional PQ refinement after first-stage compressed search; explicit code memory and candidate refinement factor. | CPU API availability is not proof of a qualified GPU implementation at this memory limit. A6B initial code plus separately trained refinement is not automatically a prefix of the current8B codec. |
| [ScaNN configuration](https://raw.githubusercontent.com/google-research/google-research/master/scann/docs/algorithms.md) and [AVQ paper](https://research.google/pubs/accelerating-large-scale-inference-with-anisotropic-vector-quantization/) | Partitioning, approximate scoring and more accurate rescoring are jointly configurable; AVQ changes quantization loss to preserve useful inner-product rankings. | Original AVQ motivation is MIPS. BIGANN uint8 squared-L2 quality and native GPU cost require validation; AVQ is not a drop-in proof of better6B codes. |
| [FusionANNS, FAST2025](https://www.usenix.org/system/files/fast25-tian-bing.pdf) | Multi-tier filtering/reranking, reducing redundant page reads, and ordinary raw-vector locality. | Its CPU/GPU/SSD implementation is not the specified HBF endpoint; its compatible layout/dedup components remain a baseline. |
| [Quantization Beyond Uniform Bit Allocation](https://arxiv.org/abs/2608.19388) | Nonuniform bit allocation under a fixed memory budget, instantiated for PQ and SQ. | Reported setting emphasizes Matryoshka embeddings and dimension-bucket allocation; it is not evidence for arbitrary per-vector/per-list variable-rate GPU scanning on SIFT. |
| [Recast, §§3–6](https://arxiv.org/html/2611.02765v1) | Fixed-memory quantization, uncertainty-based refinement, uneven dimension grouping, implicit list-offset raw addressing, page merging and accelerated in-memory search in one storage system. | CPU/SIMD/SSD rather than the current GPU/HBF stack; its probabilistic candidate rule and metadata must satisfy this task's quality and memory contract. |

Recast is particularly close: code/raw order eliminates resident record-location entries, while a separate disk map serves updates. Thus “spend fewer bytes on addresses to improve encoding/rerank” or “co-design quantization and raw retrieval” is already covered at the architectural level. Its dimension grouping is a quantization construction, not raw-record page grouping; keep those meanings distinct. None of these sources establishes the exact trained HBF bank placement, but absence of that hardware name is not novelty evidence.

## Actual feasible address choices

1. **Implicit within-list geometry:** physically co-order PQ and raw records; list/local rank determines raw bytes. This requires a real rewrite and native tie/quality qualification, but no resident per-vector map. Add the same compact per-list bank-address rule to every compatible comparator. This remains the first structural baseline for both codecs.
2. **Page directory after that grouping:** permute whole logical pages and use a directory costing `entry_bytes × number_of_pages`, with actual cell extents, files, crossings and receiver buffers charged. This can allow richer bank placement without a record map. It does not permit arbitrary regrouping across lists. One vector crossing a logical page boundary may map to nonadjacent physical pages and must produce both real addresses.
3. **Arbitrary record regrouping:** selected PQ positions need a locator for page and slot/byte position unless the producer/index is genuinely restructured. A32-bit locator over1B records alone costs4GB;6B instead of8B frees only2GB in nominal code storage. Additional compression, nonresident lookup, replication or a new code/list layout needs an explicit design and measured cost. Calling it “page mapping” does not remove the per-record association.

Allocate directory, IDs, descriptor/sector payload, top-k workspace and safety reserves **before** determining producer arena size. The6B configuration's larger R also consumes more output and raw staging. Actual remaining memory is an allocator observation, not simply8GB minus6GB. A directory feasible on6B may still force different dispatch or poorer overlap. On8B, a compact rule may remain feasible even if a directory does not; compare different feasible representations honestly rather than equating representational power.

## One minimal discriminating experiment, proposed only

Use one frozen development cohort and the same real rewritten geometric index/order for all compared pipelines; do not open confirmation data or combine existing16/64 summaries. Before launching, freeze a single matched-quality, total-GPU-memory allocation comparison:

- 8B with implicit geometric addressing and the strongest feasible compact bank rule;
- 6B with the same implicit geometry/rule, retaining available memory for its ordinary producer arena;
- 6B with the same grouping plus a charged page directory and training-only bank placement;
- the strongest compatible alternative use of that directory's actual byte budget: ordinary PQ refinement/caching, selected on development data before the comparison. All extra code/cache memory, producer work and cache-state assumptions are charged; a cold-state cache receives no hypothetical warm hits.

The6B implicit arm isolates the directory's incremental benefit. The8B arm is the stronger-precision alternative. The final arm tests the opportunity cost of the memory, not merely whether the directory physically fits. Compare complete per-query measured GPU dependencies plus the same separately labeled finite HBF response model, including routing, arena-induced dispatch, descriptors, receive storage and exact scoring. A physical HBF result remains unavailable without the endpoint. Recheck actual raw candidate quality for every arm; do not borrow quality from a different precision or selection rule.

The necessary residual is: at matched quality and total memory, useful trained page placement lowers the **actual critical-resource completion** enough to offset extra6B candidates, directory accesses and any lost arena capacity, while the compatible refinement/cache allocation and implicit geometry cannot achieve the same result. If gains occur only against IMI-only layout, an uncharged map, or a weaker producer, reject that mechanism interpretation. A positive comparison would establish allocation/implementation value; a generic search over these knobs is still autotuning, not by itself a new algorithmic contribution.

No benefit in microseconds is predicted here. The current joint training results must first show that useful bank/layout improvements survive existing-query replay; then the address-constrained deployment test can determine whether there is a system effect worth qualifying on untouched queries.
