# Native path audit: directly implementable measured pipeline

2026-11-18, independent source-only audit by native_path_audit. No GPU, numerical analysis, query execution or source mutation. This recommends an implementation path, not a performance result.

## Recommended path

Use the existing **full BIGANN-1B 6 B PQ corpus on GPU, R=50,000**, live 317-cell routing, actual raw records from the two original IMI files, and exact GPU uint8 squared-L2/top10. This is a GPU-native candidate/consumer pipeline with an explicitly charged CPU routing and storage bridge. Do not label it GPU-initiated I/O. Do not use the older 4 B Python concatenate/argpartition prototype as the strongest GPU baseline.

Source modules in `ivf-shared-layout-2026-11-18/`:

1. `adaptive_native_producer.ResidentProducer(6, paths, books, counts, starts, centers, max_r=50000, expected_file_sha=...)` loads and hashes the full 1B packed code corpus, retains compact implicit-ID metadata and LUT state.
2. `ordinary_serving.OrdinaryServing(p,50000,'custom')` creates one reused bounded selection arena. `run(cells,q)` includes host metadata preparation, upload, LUT/ADC and full/tiled topR selection; output stays on GPU. `positions()` is an explicit CPU export, whose cost must be charged if used online.
3. `device_descriptor_frontend_r50k.DescriptorFrontend(p,k,raw_page_offsets)` produces actual original-IMI page/sector descriptors and reconstruction references on the producer stream. Allocate its persistent outputs **before** sizing the producer arena, then `attach(serving)`, `prepare(cells)`, `run()`.
4. `sector_raw_consumer_hierarchical_r50k.HierarchicalSectorConsumer(p,k)` plus `attach(serving)` implements exact GPU record scoring and ordinary hierarchical top10. Allocate before the producer arena. Its payload is 192R bytes, keys 8R, retained indices 4R, plus96 B output; frontend storage is81R+1296 B. These are real allocations, not HBF buffering claims.

The 50k frontend/consumer has synthetic correctness tests including391-block prefixes, crossing records and exact keys. Existing actual corpus raw-consumer timing evidence is chiefly the20k interface; therefore run actual6B/R50k integrated correctness before timing. Do not inherit synthetic performance claims.

## Exact input identities

Remote root `/home/kexin/ivf-shared-layout-2026-11-18`:

- `resident6/full_pq8x6_file0.bin`, `full_pq8x6_file1.bin`; completion/audit files `full_pq8x6_complete.json`, `full6_complete_audit.json`.
- `resident6/pq8x6_centroids_canonical.npy`, `pq8x6.faiss`; preserve owning centroid arrays (earlier corpus experiments had a repaired lifetime bug).
- `/data/bigann1b-gate/imi-layout.npz`: `counts`, raw page `offsets`; `/data/bigann1b-gate/imi-centers.npz`: centers.
- Query/GT `/data/bigann1b-gate/query.bin`, `gt.bin`, both8 B headers; query uint8[10000,128], GT uint32[10000,100].
- Actual raw files `/data/bigann1b-gate/imi-runs/cells.bin` and `/home/kexin/bigann1b-imi-runs/cells.bin`.
- Raw record is132 B: little-endian uint32 original ID followed by128 uint8 dimensions. Cell begins at `offsets[cell]*4096`, belongs to file `cell%2`.
- Descriptor byte namespace is `(file_id<<50)+file_byte_offset`, so page namespace is `file_id<<38`. It is not a disk byte offset or hardware bank address. Remove namespace before `preadv`.

Open raw files read-only with O_DIRECT; use4096-aligned buffers and complete page/extents. Record actual submitted bytes and gap overfetch. Sector extraction after a full NVMe page read may reduce CPU→GPU bytes but cannot be called64 B device I/O. Preserve descriptor order when packing sector payload: consumer refs index that order, not a separately sorted I/O order.

## Live routing is mandatory

`resident6/audit_native_routing.py` demonstrates an existing fast CPU FAISS `MultiIndexQuantizer(128,2,10)` using the exact centers. Use one persistent trained quantizer and `search_c` into preallocated317-cell output. Convert FAISS cell IDs with `((I & 1023)<<10)+(I>>10)`.

The existing audit says all2000 development query **probe sets** match legacy routing, but none has identical ordered probes. TopR ties depend on candidate ordinal, so live MIQ order is a new deterministic ANN policy. It needs its own actual-output quality checks; old selected-position or top10 hashes cannot be inherited merely because probe sets match. `FAST_MIQ_QUALITY_PROTOCOL_DELTA.md` explicitly supports this new-route qualification. Reading `validation2000_routes.npz` is allowed for offline checking, not free online routing.

For an initial exact-reference integration, implement and time the actual legacy GPU routing too. A fair final runtime comparison includes the faster live MIQ path once its quality passes. Do not preserve a slower route implementation solely to keep arbitrary old ties without reporting that choice.

## Critical concurrency hazards

`OrdinaryServing` is explicitly **single-flight**. Producer `q`, cells, meta, ends, LUT, output and scratch mutate per query. Frontend expanded-page scratch aliases the producer score arena; hierarchical top10 also aliases that same arena. Calling `run(next_query)` while previous I/O is pending and then consuming previous records with these objects silently corrupts the query or references.

Start with a correct serial end-to-end baseline, then pipeline only after isolating per-query query-vector, output descriptors, reconstruction references, payload and completion state. Either snapshot/copy the small persistent per-query state into bounded slots before reuse, or give each active slot separate persistent state. Consumer scratch may be shared only under the GPU scheduler's explicit ordering. Do not duplicate the full6 GB code corpus. Allocate all pipeline/cache/consumer state before the greedy producer arena chooses its capacity.

On host, issue tasks and buffers must also be bounded. Active queries must retain enough bytes to complete their next demand; speculation cannot exhaust progress capacity. Distinguish admission wait, producer waiting for GPU, I/O executor queue, actual `preadv` duration, host unpack, H2D queue/transfer, GPU consumer queue/kernel, result copy and completion.

## Strong compatible controls and quality

Existing native confirmation (actual GPU-selected candidates then CPU raw integer rerank) gives6B/R50k mean recall@10≈.961523 and4B/R200k≈.961816 on1024 queries; it does not measure this integrated path. Old6B development2000 passes the empirical mean≥.95 and fraction(recall≥.9)≥.9 gates narrowly. Recheck quality of actual current returned IDs, especially under new route order and concurrency.

Use the existing custom persistent producer as the initial strong producer. Prior matched actual64 evidence found the compatible cuVS producer slower, but that is not global optimality.8B/R20k reduces raw demand but has a slower producer and leaves very little device memory; it is a legitimate later matched-quality configuration, not automatically a better baseline.4B/R200k is an important stronger-compression comparator if claiming codec optimality, though integrating it requires larger descriptors and staging than the current50k ABI.7B is not a prequalified full-corpus runtime and should not block getting one real timeline.

At minimum compare serial versus bounded asynchronous cross-query execution, page coalescing, I/O concurrency and pinned staging, with actual GPU scoring. Ordinary cache can be added under the same total memory cap; retain cold and warm identity. Avoid claiming every compatible baseline exhausted from this finite screen.

## Measurement boundary

Record a real monotonic arrival and full-result completion for every request. Host timestamps surround actual APIs; CUDA events identify device execution and waits on actual streams. NVTX/Nsight can corroborate gaps and overlap if available; events alone must not be summed across overlapping stages. Preserve candidate IDs/addresses, query IDs, actual returned top10, phase events, resource occupancy, rejected/failed requests and backlog.

This closes a real **GPU+NVMe** pipeline. It can determine which component limits that deployment and falsify some GPU-side hypotheses. It cannot measure HBF sense/banks or transfer the observed NVMe bottleneck to HBF. A decisive statement should name the measured implementation/device/configuration and separate serial stage latency from open-loop sustainable throughput.
