# RaBitQ-SSD source audit and remaining hypothesis

2026-11-18. Source reviewed read-only on cloudsys02, commit `d789340e65be58806c502ddd1be6c19c9dc4805f`. No experiments run by this reviewer. Parent reports official build passed; this document does not assert search results.

## What is already implemented

In `rabitqlib/index/ivf/ivf_ssd_boundary_qd_ms_common.tpp`, scan filters records at line 2518 and queues a completed page's surviving candidate set when reaching a subsequent candidate-bearing page (2532), or finalizing the list (2576). Raw completion (2964) and extra-bit completion (3028) iterate saved candidates, recheck the current threshold, compute distances and update the heap. Thus completion does not score every physical occupant. However all occupants in a contiguous list page have already received prefix scoring before the page is issued. Adding 'score page mates early' does not expose future in-list work; it mostly recomputes already-pruned points. Bounds are those of this approximate method, not a global exact-neighbor guarantee.

The implementation already overlaps 32-record prefix batches with completed I/O processing, page priority, bounded I/O and issue-time pruning. Any proposal must compare against that complete combination, plus full-ready candidate scoring/reordering when its CPU cost is affordable.

[Source at pinned commit](https://github.com/VectorDB-NTU/RaBitQ-SSD/blob/d789340e65be58806c502ddd1be6c19c9dc4805f/rabitqlib/index/ivf/ivf_ssd_boundary_qd_ms_common.tpp).

## Representation and layout

The same source's `compute_centroid_order` at 1116 sorts L2 lists by ascending squared centroid distance; IP uses negative centroid dot product. This is radial ordering, not angular page clustering. List pages use their own page-prefix ranges. Tail capacity is not automatically shared across lists.

At `init_layout_metadata` (775), raw SSD records occupy padded dimension times element size, while extra-bit records occupy the nonresident sign-code suffix plus `ExDataMap` bytes. Occupancy is max(1, floor(4096/record_bytes)); each request spans ceil(record_bytes/4096) pages if needed. Consequently raw fp32 at dimension >=1024 has no multi-vector packing opportunity in this representation. Layout gains measured on raw data cannot be transplanted numerically to extra-bit refinement or vice versa.

Cross-list packing requires explicit record-to-page/offset metadata and per-record centroid/probe context; the current completion representation stores a single probe index per page. It also creates a choice: score only selected-list occupants, or expand the search policy to additional lists. The latter must be charged and recall matched. Reordering resident prefix records together with each new physical layout is an essential cheap baseline before claiming a decoupling advantage.

## Build and reproducibility

[Official README](https://github.com/VectorDB-NTU/RaBitQ-SSD/blob/d789340e65be58806c502ddd1be6c19c9dc4805f/README.md) documents Linux x86-64, CMake, g++, libaio, OpenMP, native CPU compilation, and FAISS/numpy Python. `train.fbin` names the database, not held-out training queries. Query split independence must be managed separately. Streaming builds need a reordered scratch copy. Default lists target about 1024 records; default representation is extra bits, not fp32 raw. Set explicit nprobes and validate tuning on validation queries; do not use the query driver's recall-based probe selection on the final test set. For a semantic control set drain_alpha=1 before evaluating its approximate aggressive setting.

Pin `RABITQ_ROTATOR_SEED` as well as clustering's separate `--seed`. Remote grep verified `clustering/two_level_kmeans.py` draws a random default seed (441) and uses it for sampling and kmeans. Identical rotation alone does not reproduce the index. Preserve actual centroid/assignment files, splits, build flags and hashes. Fix candidate policy and seed across layouts. Native source includes CPU search; compiling it is not evidence of GPU or HBF execution.

## A falsifiable system hypothesis

There is no inherent conflict between co-access packing and all-pruned-page packing at a fixed threshold. With survivors S(q,tau), both minimize E[sum over pages p of 1{p intersects S(q,tau)}]. A purported proof of opposition at a fixed survivor set would be wrong.

A real conflict can arise when a page changes the future threshold, when ready times differ, or when packing collocates parallel work on a bank. This motivates measuring a narrower hypothesis: a shared geometry/workload layout improves early useful exact results enough to suppress later page admissions, after the baseline already orders known work by estimated utility and reevaluates pending requests. Train with query-prefix features and page survival correlation, while validating independently; do not optimize only fixed full-query coaccess counts and call the resulting replay a feedback-aware result.

The core discriminating ablations are: same physical pages plus better issue ordering; new pages plus identical ordering; new prefix order with matched physical order; fully scored ready-set sorting; page completion scoring only known selected-list records; cross-list packing with all auxiliary metadata and scan costs charged. Compare radial ordering, within-list geometric clustering, FusionANNS-style buckets, and query-trace hypergraph layouts. If sorting the complete ready set removes the advantage, the residual is scan/compute scheduling, not a new HBF cache mechanism. If a modest host page buffer removes repeated senses, report that applicability boundary.

For HBF, distinguish fewer unique pages from avoiding a second sense while a page remains in its one-bank buffer. The first effect can transfer to SSD; only the second motivates HBF residence-aware control. High-dimensional extra-bit packing, tiny in-flight metadata, and cross-query interference are promising settings to test, not established wins.
