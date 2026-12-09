# Functional sector-payload consumer: source-review contract

Status: the single authorized remote component run and independent terminal artifact audit both passed. Files: `sector_raw_consumer.py`, `test_sector_raw_consumer.py`. Scope is actual8B custom R20k, only existing validation q1793/q111, three passes after tiny/startup guards. Frozen producer, selector and descriptor sources remain unchanged.

## Data and exact output contract

The existing device frontend produces sorted record positions, three sector-request indices per132-byte record, and its first-sector byte offset. Original IMI packing guarantees four-byte record alignment, so exactly three64-byte sectors cover every record. Shared sector requests remain deduplicated. The consumer reads bytes directly through those references; it does not first materialize another132R compact copy.

The first four reconstructed bytes are decoded explicitly as little-endian original ID. The remaining128 bytes are uint8 vector coordinates. The query buffer contains exact float32 representations of uint8 query coordinates; casting each to integer is exact. Squared L2 is accumulated in unsigned32: maximum128×255²=8,323,200, safely below2²⁴. Each record's exact total-order key is unsigned64 `(distance << 32) | originalID`. Valid IDs are below1B, so the all-ones sentinel cannot collide. The immutable corpus has unique original IDs; the CPU fixture independently checks uniqueness in each selected set.

One ordinary kernel computes all R keys; another single256-thread block performs ten repeated parallel minima, excluding keys at or below the preceding winner. This implements exact top10 by `(integer squared L2, original ID)` without allocating another R-size buffer. It is a simple reference, not a fastest-top10 or novel algorithm claim. Input bounds, frontend error state, record offsets, sector-reference range and original-ID range set a device error flag before unsafe reads. A future asynchronous receiver still needs a completion protocol; this fixture calls the consumer only after every required sector is loaded.

## Allocation and lifetime

After actual corpus/producer initialization and before sizing the reused selection arena, the consumer deletes the existing132R raw-record allocation and replaces it with192R bytes, enough for all3R sector responses. It keeps the existing8R raw-distance allocation as unsigned64 compound keys and the4R index allocation charged. Total raw staging is204R=4,080,000 bytes atR20k, +60R=1,200,000 bytes over the prior144R ledger. It adds96 persistent bytes for ten keys, an error word and padding; allocator rounding remains observable in snapshots.

The original `ordinary_serving.py` source remains immutable and its legacy144R reporting constant is overridden in every new harness memory report by actual204R. Descriptor persistent storage81R+1296 and pinned route metadata remain separately charged before arena sizing. Frontend scratch aliases dead ADC scores only after selection; this consumer reads persistent descriptors and writes only payload/key/top10 storage. Candidate positions and descriptors remain owned and live until consumption completes. The next single-flight query may reuse them only after stream completion. No driver-reserve borrowing or extra device fixture allocation is allowed. Full/tile capacities must be recomputed and reported; previous capacities cannot be reused.

The full192R final-sector payload allocation remains reserved through all-arrival exact scoring. No completed sector slot is recycled early and there is no compact132R destination or streaming assembly. A physical RX FIFO or additional receive pipeline is absent from this implementation and would require additional memory accounting; the192R reservation does not silently include such a queue.

## Functional fixture and independent reference

The CPU fixture reads actual raw files and builds the bytes for the exact selected sector union. A separate direct132-byte-record read computes all original IDs, exact integer distances and lexicographic CPU top10, independent of GPU assembly. Raw file size/mtime and first-MiB hashes are checked against the completed index source manifest at start/end; layout, codebook, full code SHA, route order, query and native candidate references retain the descriptor harness's provenance guards.

After GPU descriptors are ready, diagnostic CPU export obtains their order and uploads corresponding sector bytes directly into the preallocated192R buffer. No extra device copy is allocated. This CPU/PCIe loading is a **functional fixture outside the component timer**, not HBF ingress or response timing. It is reported separately. Once the upload stream is synchronized, the timed consumer launches exact-key and top10 kernels. Every R key and all ten output keys must match the independent CPU reference bit for bit; candidates must remain unchanged. Actual descriptor/raw output NPZs stay remote.

Tiny GPU tests before corpus allocation cover zero-distance ties including originalID0, reverse ID order, maximum uint8 distances, mixed distances/ties and record offsets0..60. Existing frontend tiny merge/crossing guards remain. Actual two-query startup and repeated varying-shape runs check the complete pipeline with functional fixture loading between components. No64-query extension or fresh confirmation is included.

## Measurement endpoints and exclusions

Report separately (1) already-routed CPU input to GPU descriptors-ready, including ordinary producer and frontend dynamic dispatch, with the enlarged charged arena; and (2) fully preloaded sector buffer to exact GPU top10-ready, with wall and event intervals. Between them lie diagnostic export, CPU fixture work and PCIe upload, all explicitly excluded from component timings. Consequently there is no contiguous measured HBF end-to-end path and no demonstrated overlap.

This measures an ordinary functional consumer only. It does not implement an AXI issuer, request credits, arrival scheduling, HBF responses, simultaneous ingress/assembly, or physical throughput. A separately modeled response phase may later be combined only under explicit serialization/interference assumptions; adding independently measured/modelled components is not a measured E2E result. Ordinary fixed-shape frontend/consumer graph reuse may be legal but remains unmeasured; no optimization sweep is included.

## Executed component interface

Remote root: `/home/kexin/ivf-shared-layout-2026-11-18/resident8/sector_raw_consumer_interface2_v1/`, with results, accounting, aggregate and actual frontend/raw NPZs; sibling log `sector_raw_consumer_interface2_v1.log`. Local aggregate only: `sector_raw_consumer_interface2_aggregate.json`. Reviewed consumer source SHA `55293fdb8ab1fbf41836ac5e528641e78b1fbbc23d67ffe6144fb8095fec7eb0`; harness SHA `18cca35b9aabb0daf2870fc0832d4ce443f0f82ed226410da9abf7fd7999c03f`. Both terminal hashes match. The process exited0, NVIDIA compute-process list was empty afterward, and the CPU model agent was notified that the timing reservation ended.

All four frontend corner tests and three consumer tests passed. Both actual-query startup cases and all six measured cases matched every one of20k compound keys and the exact original-ID-tied top10. Descriptor/candidate checks also passed. Actual payload bytes were loaded from the source raw files through the explicit CPU fixture.

Independent CPU direct-raw audit passed all eight raw outputs and all eight descriptor outputs, verifying every20k key, exact top10, frozen candidates and allocation order. Remote audit: `resident8/sector_raw_consumer_interface2_v1/independent_raw_consumer_audit.json`.

| Query | Path | Median descriptor-ready wall | Median consumer wall | Consumer wall min–max | Median consumer event |
|---|---|---:|---:|---:|---:|
| 1793 | Full | 2.265899 ms | 101.928 µs | 100.095–134.725 µs | 94.208 µs |
| 111 | Tiled | 4.225714 ms | 100.830 µs | 97.218–140.666 µs | 92.288 µs |

All three passes are retained. These are finite ordinary-dispatch component measurements, not latency floors, a representative population, or a sustained-load test. The fixture export/order/upload median was2.238/2.177ms, excluded from consumer and prefix intervals. It neither estimates nor measures HBF ingress; these component clocks are separated by CPU diagnostics and transfer.

Actual raw staging is3,840,000-byte sector payload +160,000-byte compound keys +80,000-byte retained indices =4,080,000 bytes, plus96-byte consumer output. Replacement and frontend output allocation occurred before producer arena sizing. The resulting producer workspace was36,174,920 bytes, fullcapacity8,893,984 and tilecapacity8,388,608. This happens to match the frontend-only capacity under observed allocator granularity; it was recomputed, not copied. Terminal pool used/reserved8,053,532,672 bytes, 1,200,128 above the frontend-only run; runtime free remained8,912,896 bytes. The unchanged runtime-free granularity does not erase the charged payload increase or establish additional universal capacity.

No physical RX FIFO was allocated, and no async arrival/issue implementation was exercised.192R remains reserved through all-arrival exact scoring. A model must preserve that lifetime and charge any additional RX/controller resources separately.

## One stronger ordinary top10 control

The single-block ten-pass implementation above is a correctness reference, not a strong cost floor. The separately reviewed alternative, `sector_raw_consumer_hierarchical.py` with `test_sector_raw_hierarchical.py`, has completed its one authorized two-query comparison and independent terminal artifact audit, both PASS. It partitions R keys into256-key blocks, selects each block's exact ten smallest keys, then selects the global ten from their union. Any global top10 key must be in its own block's top10, so this is exact under the same unique `(distance,originalID)` order. Tail slots carry the all-ones sentinel, which cannot equal a valid key and is ignored by the final selection.

At R20k there are79 blocks and790 local winners. Their6,320-byte output aliases the dead candidate-score/frontend-scratch arena only after frontend completion. It does not overlap persistent record-sector references, selected positions, raw keys or top10 output. No new persistent storage or RMM allocation is added;192R final payload ownership,204R raw staging,96-byte consumer output, frontend metadata and reserve remain identical to the first reference.

The new harness compares both algorithms on the same actual2-query fixtures and same full8B budget. Each algorithm recomputes exact keys and top10, includes ordinary launch overhead, and receives the same fixture re-upload before its component timer. Algorithm order alternates across the three passes; all results are retained. One producer/frontend execution is shared for each query/pass and must not be counted as an independent observation for each algorithm. Fixture upload remains excluded and not an ingress model. Tiny tests include equal-distance reversed IDs including0, maximum distance, best keys concentrated in one block or spread across blocks, and final blocks with1 or9 valid keys followed by sentinels. Every block's local union is checked, along with all exact keys/global top10.

This is one standard hierarchical alternative, not a parameter search, new selector policy, or novel mechanism. Old sources/results are preserved. The sole run followed source review, root authorization and CPU model reservation release; no64-query extension or further optimization grid is scheduled.

Remote results: `resident8/sector_raw_hierarchical_interface2_v1/`, sibling log `sector_raw_hierarchical_interface2_v1.log`. Source SHA `a1773bdc031868c7d6293b37b53ba59357821240e2d0c1ebd2e4a2b80d04fff5`; harness SHA `871f75c42ff57dec859719e5a0afc598ae1cd38c2d4e9e4f4b980f459e3b5070`, unchanged at terminal. Local aggregate: `sector_raw_hierarchical_interface2_aggregate.json`. GPU process exited0 and the compute-process list was empty after release.

All four frontend and five hierarchical tiny cases passed; both algorithms matched exact all-R keys/top10 in the two actual startup queries and all12 timed algorithm/query/pass cases. Local union guards covered partial-block sentinels. The same204R raw staging,96-byte output, frontend metadata and6,320-byte alias were charged; terminal pool/free and full/tile capacities matched the preceding consumer run.

| Query | Single-block median wall | Hierarchical median wall | Hierarchical wall min–max | Hierarchical median event | Shared prefix median wall |
|---|---:|---:|---:|---:|---:|
| 1793 | 95.160 µs | 73.897 µs | 72.631–81.165 µs | 67.136 µs | 2.275577 ms |
| 111 | 98.933 µs | 73.672 µs | 72.400–78.451 µs | 67.456 µs | 4.214701 ms |

These comparisons use the same run, fixture re-upload before every algorithm and alternating algorithm order across three passes. Prefix measurements are shared, not independent replicated observations. Both consumer intervals include exact raw distance generation as well as top10, and fixture work remains excluded. The ordinary hierarchical reference improves this implementation's component cost; no fastest-possible cost, intrinsic floor, representative workload speedup, ingress measurement or E2E result is established.

Independent terminal audit: `resident8/sector_raw_hierarchical_interface2_v1/independent_baselines_audit.json` verifies all8 descriptor and16 raw NPZs bitwise against the independently direct-raw-audited prior outputs, all source hashes,12 timed-row membership/guards and204R+96B/6,320B-alias accounting. No new GPU execution was used for the audit.
