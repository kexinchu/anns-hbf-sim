# Independent serving review

Reviewer: nav_prior_art; static source review and remote CPU package introspection only, no GPU execution. Reviewed `cuvs-support/serve_bridge.cpp`, `serve_quality.py`, `mixed_resource.hpp`, and `mixed_vmm.hpp` while assets implemented the support path. This is not a runtime correctness or performance certification.

## Correctness issue found and corrected

The original refinement loop reused pinned `hv` immediately after `staging.set(hv)`. Installed CuPy is14.2.0; its `ndarray.set` implementation submits `copy_from_host_async` without waiting. The next CPU `np.take` could overwrite the buffer during H2D; the temporary host `sm` mapping also required lifetime protection. GPU stream ordering alone does not protect CPU writes. [Official14.2.0 source](https://raw.githubusercontent.com/cupy/cupy/v14.2.0/cupy/_core/core.pyx).

Assets added `copy_done.record()` after both H2D copies and `copy_done.synchronize()` before the next loop reuses host data. Static re-review closes this race: host reuse waits for transfer completion, device staging overwrite remains ordered after the previous kernel on the same stream, and final answer.get synchronizes before the next refine call. The tiny mixed-hit/miss correctness test still must pass; source review is not that test.

## Mapping and accounting

For raw4KiB pages containing two512-dimensional FP32 vectors, cache references use `2*cache_slot + vector_parity`. Miss references encode either the deduplicated vector slot or `2*deduplicated_page_slot + parity`, with a negative tag. These mappings are consistent with the score kernel. Cache hits directly reference device cache and do not incur payload H2D; only misses are staged. Misses are deduplicated within each refinement chunk. Repeated misses across chunks are counted as deliveries, while distinct pages are reported separately; do not equate those metrics.

The resource architecture shares one device ledger across C++ cuVS allocations, VMM device placements and Python CuPy arrays via RMM callbacks. Host16GiB is explicitly a **pinned** budget: VMM host allocations plus pinned staging. The65.536GB CPU raw backing, ordinary host arrays and RSS are separate, not violations of a nonexistent total16GiB CPU budget. Exported host peak and physical-device samples improve auditing, but physical allocation/context/library overhead and allocator rounding must remain separately visible.

Python placements divide requested MiB by2; the updated runtime assertion requires actual VMM grain2MiB. Prefer checking this immediately after index creation rather than only after a query. A2MiB VMM allocation unit is a placement constraint, not an observed HBF transfer or sense unit. GPU loads from host mappings generate smaller transactions; physical HBF page/sense accounting needs actual access evidence and a declared mapping model.

The current CABI/allocator is suitable only for the declared fresh-process lifetime. `nav_destroy` cannot safely run while Python arrays or callbacks still reference the State, and the process-global RMM resource must be restored before State destruction. The runner currently does not claim reusable in-process teardown.

## Provenance and isolation

Initial code checked only GT.complete and post-run manifest hashes. Assets added full matrix-file SHA checks, build row-count checks and source-manifest identity before GPU work. Formal calibration binds GT N/D, base/query hashes, dataset manifest, exact split and the completed strict-ID reference hash. The original query hash is pinned. Tiny uses training0:8; support/calibration uses4096:4608, without reading final test answers for tuning. Add pre/post file-stat and code/library identity checks for the formal frozen run; a manifest hash alone cannot detect a changed payload.

## Baseline fairness and timing limits

Uniform placements are explicitly support/calibration screening, not the strongest ordinary page cache. A raw-cache-heavy arm only caches terminal raw data. A strong ordinary cache must be allowed to retain learned hot graph/code placement pages together with raw pages; compare this compatible mixture with code-heavy and navigation-heavy alternatives under the same total device ledger and recall. Otherwise the experiment confounds cache type with artificially restricted eligibility.

`nav_search` synchronizes a kernel that dereferences both device and host-mapped pages. Its duration includes remote-memory stalls and cannot be labeled pure GPU computation. Raw gather, host control, transfers, score kernel and selection need separate timing boundaries, with overlap accounted causally. This support path intentionally allows concurrent offline tasks and cannot provide formal endpoint performance numbers. HBF3TB/s/sense/bank conclusions remain models until access dependencies are captured and replayed with explicit assumptions.
