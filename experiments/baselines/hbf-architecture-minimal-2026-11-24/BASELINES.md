# Compatibility and evidence ledger

This file tracks capability, not measured superiority. Numerical outcomes belong in final result files.

| Control | Why required | Important accounting/validation |
|---|---|---|
| Native cuVS IVF-PQ, shared coarse partition, multiple code lengths | Separates code precision from routing | Independent builds changed coarse centers substantially; use common centers and residual-trained codebooks through native `build_precomputed`, verify all 10,004,480 labels exactly equal |
| Author GPU IVF-RaBitQ, resident no-raw-rerank | A stronger compressed method may eliminate the external-data path | Raw squared L2; remove the old T2I IP-to-L2 lift; serving allocator <=8 GiB; quality measured on the same held-out queries |
| Native cuVS CAGRA VPQ | Fully resident compressed graph fits this capacity point | Whole corpus, native graph build and search, tune single-/multi-CTA, include terminal rerank if needed; graph build resource usage separate from serving |
| Native GustANN coupled page access | Existing GPU graph path with exact result semantics | Native kernels, training-only full-page GPU cache, bounded staging and contexts |
| GustANN resident adjacency + deferred raw rerank | Removes a premature coupling using existing GPU/memory capabilities | Preserve entire expanded-node order and final FP32 results before claiming same-algorithm equivalence; charge resident adjacency against cache capacity |
| Geometry-R32 vs locality-R32 from the same R64 pool | Isolates edge-selection effects | Original canonical records were sorted by ID: geometry is freshly computed from raw vectors. Both arms retain identical per-node degree. No connectivity guarantee or free new edges |
| Candidate-only vs full-block-prefetch PQ | Narrow materialization intervention | Same native PQ/filter and fine vectors; bounded prefetch may stall until global candidates appear. This alone cannot reject an arrival-driven block algorithm |
| Arrival-driven full-block FP32 scan | Tests an actually different organization | Same data-derived partition, actual row-major full pages, per-query route mask, bounded arrival/consume, native filtered BF versus tuned SGEMM + top-k, extra query-vector pairs counted |

## Evidence restrictions

- A cuVS API can return a top-k **set without sorted order**. Any prefix-width quality measurement must explicitly sort the returned distances with an ID tie rule. Earlier exploratory unsorted-prefix records remain invalid and must not enter comparisons.
- A CUDA event interval around a host API call can include stream idle time while the host dispatches or JIT-compiles. Warm the exact shape/configuration, distinguish stream elapsed time from actual GPU busy time, and do not use the former as an unconditional compute lower bound.
- The current corpus contains 20.49 GB of raw vectors. An 8 GiB serving ceiling is imposed on the 48 GiB A6000. The full raw array may be used during offline index construction and independent ground-truth checks only; it is not a legal serving cache.
- The HBF simulator's performance gate stays closed. Conditional bandwidth/page-supply reasoning does not establish physical HBF end-to-end speed, sense utilization, bank imbalance, or a need for a controller redesign.

## Verified construction/semantic facts (not performance results)

- Eight query IDs spanning tuning/evaluation were recomputed over the entire corpus using CPU FP64. All top-10 sets matched existing native cuVS squared-L2 ground truth; corpus/query/GT hashes are in `shared/ground_truth_check.json`.
- Both R32 edge overlays were actually constructed. 6,296,651 nodes differ between the selections. Total selected edges are identical (292,188,660). Independent CPU checks sampled 2,048 nodes; raw-distance maximum absolute error was 1.43e-7. No connectivity repair was added. See `shared/edge_audit.json`.
- Full-corpus native CAGRA VPQ256 construction completed with 5,166,507,008 bytes of index allocations after releasing raw input. Construction peak was 46,100,643,840 bytes; these are build measurements, not a serving-memory violation or serving-throughput result.
