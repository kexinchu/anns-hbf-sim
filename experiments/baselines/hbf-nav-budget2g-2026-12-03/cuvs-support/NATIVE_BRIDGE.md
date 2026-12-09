# Native cuVS26.10 bridge

Remote root: cloudsys01 `/home/kec23008/hbf-nav-budget2g-2026-12-03/native-bridge`. Large artifacts: `/dev/shm/hbf-nav-budget2g-kec23008-20261203/native-build-001` (volatile).

`offline_builder.cpp` uses public C++ host-standard FP16 views for NND, avoiding Python's non-ACE device-padded upload. Graph32 uses intermediate64; graph64 uses intermediate128. PQ64/PQ128 training uses official `make_vpq_dataset` host staging and separate process lifetime. The source enforces an RMM44GiB offline allocation cap. Context and any non-RMM allocations are outside that allocator count; five-second physical samples provide a lower bound on instantaneous physical peak. Neither number is a serving2GiB result.

The canonical FP32 corpus is unchanged. Every one of32M rows passed FP32→FP16→FP32 equality before producing the offline-build FP16 input. The original query bytes and raw squared-L2 metric remain fixed.

Each `.matrix` file starts with three little-endian uint64 values: rows, columns, item size. Contiguous row-major payload follows. Graph is uint32, VQ/PQ books are FP16, encoded rows uint8. Actual tiny PQ64 code stride is68bytes; VQ4096×512 and shared PQ256×8 books are additional. Exported `graph.cagra` uses the official graph-only serializer. Reconstructing books requires `raft::device_matrix<half,uint32_t>`, while codes use `raft::device_matrix<uint8_t,int64_t>`; these are the public owning Dataset constructor's actual types.

`reconstruct_tiny.cpp` is a separate process with a2GiB allocator cap. It validates all four exported matrix byte payloads after H2D/D2H, holds the PQ owner and graph throughout the non-owning index lifetime, and validates original-kernel search IDs/scores on training queries0:8. It passed:1024valid candidates/query,17,748,000B allocator peak. This is a persistence/API support gate, not an independent quality result.

`reconstruct_tiny_vmm.cpp` additionally uses the shared `mixed_resource.hpp` resource: first2MiB of graph and codes on device, remaining chunks host-resident. Books/query/workspace share its device ledger. This version passed native-vmm-tiny-001: all matrix byte roundtrips,1024 valid distinct candidates for each of8 training queries, actual2MiB VMM granularity. Shared device-ledger peak was9,097,472B; host-current charge10,485,760B. No ANN kernel is modified. Device ledger includes VMM rounded physical chunks plus charged ordinary device allocations; it is not a proof of every uninstrumented physical allocation. Candidate IDs and approximate distances are saved for independent CPU auditing.

`run_native_build.py` records executable/source/input-manifest hashes, waits60seconds of continuous GPU1 idleness before each phase, and stops only its own child process group if a foreign GPU1 context appears. It runs tiny graph→tiny PQ→fresh tiny reconstruction before full graph32→PQ64. GPU0's separate GT build is outside this guard. All are offline construction, so formal timing must wait for both GPUs' offline work to finish and use an exclusive serving window.

Full32M graph32, PQ64 and PQ128 offline artifacts have completed and passed remote CPU matrix schema/hash audits. The graph audit checked all IDs are within32M. Actual graph32 construction took639.94s with41,728,000,000B exact RMM peak. PQ64 took37.62s with2,387,836,928B RMM peak; PQ128 took41.53s with4,435,832,832B RMM peak. These are offline construction costs, not serving latency or serving residency. The graph/PQ64 sequence's five-second device physical peak sample was40,242MiB, including context; this remains a sampled lower bound on instantaneous peak.

PQ128 uses the same32M source and graph, VQ4096 and25iterations. It is an additional representation for calibration, not a different graph or a test-selected tuning change. Its artifacts are under `native-pq128-001/pq128`.

Full32M serving quality, independent test recall, mixed placement gains and HBF latency remain unmeasured. Current serving-gate status must be read from remote status files; successful offline construction does not establish any of those claims.
