# Graph retrieval / HBF audit

All compilation, experiment execution, numerical analysis and ground-truth generation run on cloudsys02 A6000. Local files are source and reports only.

Remote directory: `/home/kec23008/hbf-diskann-2026-11-23`.

## Scope and evidence limits

- LAION10M: 10,004,480 real FP32 vectors, D=512. This is a new corpus relative to the preceding BIGANN1B IVF experiment; absolute times are not a paired IVF-versus-graph comparison.
- The 20.49 GB raw corpus exceeds the imposed 8 GiB serving budget but fits the physical 48 GiB A6000 capacity. This experiment tests budget-constrained external storage; it does NOT establish the stricter physically-too-large-for-A6000 or same-BIGANN1B case.
- Native cuVS 26.02 Vamana build, R=64, visited_size=128, queue_size=255, alpha=1.2, two insertion passes, max_fraction=0.005. A6000 GPU 1 builds the index.
- Original vectors are approximately, but not exactly, unit length. Recompute raw FP32 squared-L2 ground truth with native cuVS brute_force on GPU 0. Do not use the preexisting cosine ground truth.
- Final query ranges: 0:512 tuning; 512:4608 independent test. Select the first L whose tuning recall one-sided normal 95% lower bound is at least 0.96, then hold L fixed across batches 64,128,256,512,1024,2048,4096. Selected L=768, 256-byte PQ; all seven test batches have recall@10=0.9693115234375. Earlier PQ64 tuning failed the quality gate and is not performance evidence at matched recall.
- Original BANG GPU kernels supply one graph baseline. The original source is preserved in `bang`; adaptations only expose host thread count and separately record expanded parent IDs. GustANN is also compiled and functionally checked with the same graph, no additional navigation index, and a host-memory backing store. Its external API time is measured separately from its narrower internal timer. Uninstrumented binaries are retained separately from page-trace binaries.
- Native DiskANN search remains CPU-based. A host-DRAM reader is a measured reference for native traversal plus DRAM copies, not a measured HBF implementation and not GPU compute time.
- BANG Base stores its full backing graph in host RAM. This can supply emulated HBF contents, but the host RAM capacity is not counted as a free on-device cache. Measured PCIe transfers are distinct from any hypothetical HBF-to-GPU path.
- HBF aggregate bandwidth is a user-specified model input: 3e12 bytes/s. No HBF device is present. Single-page latency, bank mapping, finite concurrency and sense costs are uncalibrated. Graph dependencies must be included; total bytes/bandwidth alone cannot establish end-to-end latency or a crossover.
- A logical 4 KiB page request is NOT a measured NAND sense operation. Neither its physical sense unit nor bank/page-buffer residency is established here.
- The raw-vector working/cache budget is 8 GiB; BANG staging must be counted before any modeled resident raw cache. PQ and control workspace are reported separately. A fully resident graph that exceeds this budget is not a matched serving baseline.

## Files and safety of the virtual page adapter

`build_vamana.cu` calls the native Vamana builder; `pq_encode.cpp` calls the native DiskANN non-OPQ encoder. The existing old `generate_pq` utility passed `true` (OPQ) into the encoder even with ordinary-PQ training; its failed run is retained and the replacement calls the same library with `false`.

`pack_graph.cpp` creates BANG's packed node representation and a **sparse logical DiskANN sector header file**. The latter is NOT a normal disk-backed index: its data sectors are holes. It is usable ONLY with `native_trace` and `HBF_PACKED_GRAPH=<packed path>`, which reconstructs each logical 4 KiB node page from the packed record. Never pass that sparse file to stock SSD search. It avoids physically storing page padding; modeled HBF traffic still charges 4096 bytes per requested node. Adjacency lists are sorted as in BANG's official converter; edges are unchanged.

`native_trace.cpp` preserves original DiskANN search functions and records native reader request batches. `HBF_NATIVE_READER=1` selects the original Linux reader for correctness tests on a real, existing disk index. The initial smoke test accidentally used a page-reordered index and had zero recall; identical outputs there were insufficient evidence and that check is invalid. The corrected SIFT1M test uses an original-ID graph and adapts its newer PipeANN header to the old DiskANN reader on a COPY. The corrected native recall@10 is 0.990625, BANG is 0.996875, and GustANN is 0.996875, on 32 queries. Linux and DRAM readers produce identical native top-10 IDs. This small corpus is not an out-of-core performance result.

`materialize_pages.py` can materialize a standard, non-sparse DiskANN file in remote tmpfs for unmodified readers, checking 1,024 sampled node payloads against the original vectors. It is a host-memory backing store, not GPU cache and not HBF hardware. The raw HBF model still charges complete 4 KiB pages.

`bang_driver.cpp` measures `bang_init` plus `bang_query` with synchronization, including output transfer, outside Python. Index load is excluded as startup. Timed runs do not record parent traces. A separate trace run must reproduce IDs.

`run_graph.py` waits for the successful build marker, packs the graph, tunes recall, runs all batches, and checks trace output equality. A script launch or successful compile is not a completed benchmark.

Invalid runs are preserved: host-view Vamana build (illegal CUDA address), initial GT logging typo, and old utility's erroneous OPQ encoding call. None are performance evidence.

## Final graph and canonicalization

The cuVS Vamana build completed in 2750.03 seconds. Exported adjacency rows contained repeated IDs (54,818 of 100,000 sampled rows). Canonicalization sorts and deduplicates adjacency, preserving the simple graph edge set and all IDs/vectors. The original GustANN query kernel terminates on this canonical graph; an earlier tentative termination patch was ineffective and is NOT used by final binaries.

Actual materialized 4 KiB DiskANN pages reside at `/dev/shm/hbf-diskann-kec23008-20261123/laion_unique_disk.index`, with packed nodes at `laion_unique_disk.bin`. These are distinct from the older sparse virtual index. Native DiskANN PQ training produced `laion256_pq_*`. PQ occupies about 2.56 GB independently of the raw-vector budget.

`run_final.py` executes the original uninstrumented `gustann_driver`, then `gustann_driver_trace` with host-side request recording; all test IDs must match exactly. `run_followup.py` compares four native contexts against one, at the SAME total in-flight query window B (mini-batch B/4), and profiles B=64/4096. This is a queue throughput control, not four times the query budget. Query code was restored from pristine backups before linking the pipeline driver. `-O2` applies to original CUDA kernels; there is no device `-G` debug compilation.

## Measurement versus model

Measured end-to-end search is native GustANN's host-memory page backend, PCIe transfer, GPU traversal/selection and output completion. Index load and PQ preparation are startup and excluded. Drivers are C++, not a Python per-query loop. Native host-memory backend uses synchronous host copies; this is not an HBF-native serving system.

**Critical profiler distinction:** the default build registers its host page buffers with CUDA and passes them directly to `merge_data_kernel` and `unify_kernel`. These kernels therefore include PCIe zero-copy page-read latency; few CUDA memcpy events does NOT mean page movement is free. Kernel time in the default build is not pure device-local computation. The additional `gustann_stage_driver` enables the project's existing `COPY_DATA` option in a separate build, uses native `copy_page` to stage nodes to device memory, and keeps the original search kernels. Its profile separates `copy_page` from the subsequent device-local graph kernels. Full end-to-end timing still includes all copies, request transfers and host scheduling. All staging runs must reproduce exact IDs. Staging is an existing-baseline control, not a proposed novel mechanism.

Nsight Systems 2023.4.4 initially failed the C4/B4096 capture with event-order errors; a CUDA-only retry produced a file but still had errors and missing events. Both are invalid. The final CUDA-only retry with `--cuda-flush-interval=10000` passed both error-marker and exactly-two-repetitions checks. Invalid logs/qdstrm/reports are retained remotely. Profiling overhead and representative prefix queries differ from the uninstrumented 4096-query throughput table. Union-of-activity intervals are used for concurrent streams; summed kernel durations are not end-to-end latency. Time outside recorded kernels/copies is not automatically CPU compute time. See FINDINGS.md for final results.

`analyze_final.py` replays actual request IDs through a modeled bounded LRU cache. Total raw-cache/working budget is 8 GiB: 7.5 GiB packed-node payload, 128 MiB metadata, 128 MiB staging and 256 MiB reserve. Payload capacity is 3,489,195 nodes of 2308 bytes. Initial contents are graph BFS from the fixed medoid and use no test queries. The seed resets per B; LRU carries across consecutive batches. Within-wave reads coalesce; immediate insertion is an optimistic cache-service assumption. **This cache is an offline model, not implemented in the measured native GPU path.** Measured working raw buffers remain below 8 GiB; do not claim measured cache-hit latency savings.

The HBF bandwidth model charges full 4096-byte external reads at 3e12 B/s. Per-round latency sensitivity sums max(cold bytes / bandwidth, assumed page latency) for each serial context. It assumes unlimited within-round service parallelism, no bank conflicts, and excludes cache lookup/gather overhead. It is not a calibrated HBF simulator. GPU timelines and modeled HBF time must not be summed or maximized and reported as measured HBF end-to-end latency.

The canonical graph and test outputs have fixed semantics, but LAION10M differs from the prior BIGANN1B IVF corpus. No cross-algorithm speedup claim follows. BANG PQ256 L512 reached 0.959375 on the preliminary tuning subset, and its original merge kernel cannot simply use L>512; it is not reported as a qualified 0.96 baseline. The result establishes this native GustANN configuration, not an exhaustive optimum over all graph systems, compression choices or extra navigation indexes.
