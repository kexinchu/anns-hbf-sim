# Serving-memory ledger (AiSAQ SIFT1M, FP32x128, R64/PQ32)

The resource gate is the common monitor's **observed whole-process peak RSS**, including initialization/training and output, not a sum of cache knob values. It is observed, not enforced; allocated virtual capacity and resident/touched pages differ. Hash tables, allocator retention and native/MKL loaded code must not be silently excluded.

| Component | Source-grounded allocation / applicability |
|---|---|
| Resident PQ codes | 1,000,000 × 32 B = 32,000,000 B in compact-resident; not mandatory in disk-PQ modes. |
| Node-cache payload, compact | N × (128×4 + (64+1)×4) = N×772 B. |
| Node-cache payload, full inline | Compact payload plus N×64×32 = N×2,820 B. |
| Node-cache payload, auto rearranged | Compact payload plus one PQ vector and rearrange field = N×808 B. |
| Node-cache lookup maps | Native `tsl::robin_map` for coordinates and neighborhoods; an additional map for inline/rearranged AiSAQ node data. Bucket capacity/allocator overhead is additional to payload. |
| Sample-policy counter | Native vector of 1M `(uint32 id, uint32 visits)` pairs, ~8 MB payload. Official selector retains it after training; included in current binary's measured RSS. |
| Hybrid selection temporaries | BFS vector and native BFS hash sets, plus a deduplication `unordered_set`; transient peak included in budget. |
| Rearranged ID map | Up to 1M×4 B, depending on native load/search path; auto output-map load is visible in logs. |
| Dynamic PQ page cache | Requested bytes are **per thread**, plus reader/cache metadata. 4 MiB at T8 nominally permits 32 MiB cache payload. |
| Static PQ cache | Requested code payload plus native direct/hash mapping policy overhead. A static knob is not total process memory. |
| Per-thread graph scratch | `MAX_N_SECTOR_READS=1024` × 4096 B = 4 MiB reserved per thread; not eagerly memset, so virtual allocation is not necessarily fully resident. Additional coordinates/query vectors, PQ lookup/work arrays, visited set, priority queue, full result set, AIO context and AiSAQ reader buffers. |
| Input/results/warmup | Main query/truth arrays, IDs/distances, stats/export arrays; explicit 512-query warmup is freed before timing but allocator retention remains observable. |
| Runtime/allocator | Executable, shared libraries including MKL/OpenMP, stacks, allocator arenas and metadata; captured in process RSS/PSS samples and GNU peak RSS. |

Relevant native definitions are `load_cache_list` in `src/pq_flash_index.cpp`, the cache/scratch members in `include/pq_flash_index.h`, and `SSDQueryScratch`/`PQScratch` constructors in `src/scratch.cpp` at the pinned source plus recorded measurement/cache-policy patches.

Initial NVMe feasibility examples (32 profile queries; not performance winners): compact cache0 T8 peak 58,316 KiB; auto cache0 with 4 MiB/thread PQ cache peak 66,276 KiB. Hybrid compact 175k cache nodes, L30/W4/T8: 257,232 KiB control and 252,424 KiB metrics, both within 256 MiB; uncapped BFS compact 400k, L70/W4/T8: 460,140 KiB, within 512 MiB. Each final tune/test configuration must pass its own observed memory check; preflight fit is not a universal bound.
