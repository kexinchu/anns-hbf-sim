# Remote assets and cuVS control feasibility

Inventory and preparation,2026-12-03. Existing10M artifacts remain immutable. Full prefix audit and genuine25M/32M materialization completed. A6000 tiny mapped-graph native-kernel support passed; full32M serving recall/performance is not yet measured. Native graph32/PQ64/PQ128 offline construction and tiny persistence/mixed-VMM gates completed under separate build/serving budgets.

## Completed32M input and current gate

The primary corpus was enlarged to32M after official PQ64 with graph degree4 proved runtime-supported;25M alone did not force all supported full navigation configurations over2GiB. This is a boundary within the tested official graph/PQ family, not a universal ANNS lower bound.

Remote `/dev/shm/hbf-nav-budget2g-kec23008-20261203/laion32m.fbin` has32,000,000×512 FP32 rows,65,536,000,008bytes, SHA256 `a2a7136cd2995ea58d3ee18c1e8dbf379e7300e373f2ea4731bab297803d7b4b`. `dataset32m_manifest.json` binds the unchanged old query bytes, preserved25M prefix, unused shard25 tail, and official downloaded shards26–32. Every downloaded file passed exact size, NPY dtype/shape and SHA recording. No source row was used twice to increase scale.

Full remote32M FP32→FP16→FP32 elementwise audit passed, all finite. Lossless offline-build input `laion32m.fp16.bin` is32,768,000,008bytes, SHA256 `5b542c81da87071ee59c3d8bd1d67c194b0b07396fdf817f0a714a7af57b7917`. FP32 canonical rerank and GT are unchanged. Evidence is mirrored in `evidence/dataset32m_manifest.json` and `evidence/fp16_32m_roundtrip.json`.

Installed C++ host-view build and chunked host-input VPQ training were compiled and linked through public26.10 APIs. Python non-ACE build first creates a device-padded dataset, so its host FP32 path must not be confused with the lower-memory C++ host-input path. Native `offline_builder` separates graph/PQ phases, uses a44GiB RMM hard cap, and exports exact graph/codebooks/codes. `reconstruct_tiny` reloads all four matrices, verifies full tiny byte roundtrips, constructs the public owning PQ Dataset and searches with the official kernel under2GiB. This gate passed, followed by successful32M graph32/PQ64/PQ128 offline construction. A second mixed-VMM public-owner tiny search gate also passed; full32M serving is still unmeasured.

Tiny mapped-r32-002 completed:65536rows,8MiB host graph, CUDA pointer type host, official PQ search successful, same-candidate FP32 CPU/GPU refinement checked. K512 resident/mapped PQ recall on8 training queries was.55/.55; K1024 was.675/.70. These are support diagnostics with a small codebook, not calibration eligibility or full-scale claims. Device allocator peak285,229,056bytes includes the tiny build; it is not a serving-only peak. Detailed evidence: `evidence/mapped-r32-002.json`.

## New-version amendment

New isolated cuVS26.10.00 lives at `/dev/shm/hbf-nav-budget2g-kec23008-20261203/cuvs2610` on cloudsys01. Official generated descriptors add D512/PQ_LEN8, permitting PQ64. This supersedes the26.02 minimum-code limitation below for the new baseline. At25M, PQ64 plus4-byte VQ assignment is1.7GB before codebooks/workspace: resident codes plus an explicitly host-mapped graph is a viable capacity candidate, not yet a validated serving result.

Installed26.10 removes Python `CompressionParams`. The actual sequence is `PQDatasetParams` → `make_device_pq_dataset(params, raw)` → `cagra.update_dataset(index, dataset)`. Graph-only persistence is `save(path,index,include_dataset=False)` and `index=Index();load(index,path)`. PQ Dataset owns separate storage and no Python export/save API was found; formal independent serving needs a native persistence bridge. Same-process tiny probes may retain the live Dataset after deleting raw data, but their whole-process peaks include build and are not serving-only measurements.

Prepared `cuvs-support/mapped_graph_probe.py` records a tiny normal graph-only deserialize allocation sequence, then routes exactly one known graph-sized allocation at the same ordinal to explicit mapped pinned memory. Other allocations use the original capped device resource. It retains the Dataset and allocator owners, checks host pointer attributes, and reports host bytes separately. Its tiny runtime path now passed mapped-r32-002 as recorded above; full-scale allocation/performance remains unvalidated. Python callback overhead is a diagnostic limitation. It does not claim an official out-of-core API.

## Real larger corpus

cloudsys01 has `/home/kec23008/docker-sys/OOD-ANNS/data/LAION25M/img_emb/img_emb_0.npy` through `img_emb_25.npy`. Headers confirm FP16,512dimensions,25,653,875total real image rows. Every shard except8 has1,000,448rows; shard8 has642,675rows. Existing preparation scripts select25M real rows; this is not a replicated10M corpus.

The old LAION10M FP32 corpus is **not** the naïve concatenation of shards0..9. Complete remote CPU verification of all10,004,480rows proved exact old order0,1,2,3,4,5,6,7,9,10, skipping8: zero mismatching rows and identical converted/source FP32 SHA per shard,381.24seconds. Evidence: cloudsys01 `/home/kec23008/hbf-nav-budget2g-2026-12-03/laion_prefix_audit.json`. Expanded ordering preserves those10M rows first, then appends unused real shards8,11..25 until25M. No vector is duplicated to reach the target. Naturally occurring duplicate embeddings are a separate property, not artificial enlargement.

Keep the exact old query10k bytes, not the existing25M project's text26 queries. Old query path on01: `/home/kec23008/docker-sys/OOD-ANNS/data/LAION10M/query.10k.fbin`; on02: `/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin`. New25M raw-L2 ground truth is mandatory; old10M GT is invalid for the enlarged corpus.

cloudsys02 also has a genuine official first25M Text2Image corpus at `/dev/shm/hbf_gemm25m_base.f32`,20GB FP32,D200,IP. Its source manifest explicitly records Yandex official1B prefix download without synthetic padding. It is a useful independent dataset, but must not be substituted silently for LAION512/rawL2.

## Storage and compute capacity

Live inventory: cloudsys02 root filesystem has only473MiB free; `/mnt/nvme0` about20GB. `/dev/shm` has262GiB free. cloudsys01 root has53GB free, `/dev/shm`476GiB free, host memory about937GiB available. Both cloudsys01 GPUs are RTX A6000 with49140MiB and no CUDA contexts at this snapshot. No reservation or future exclusivity is implied.

Use a new per-task `/dev/shm` directory for large experiments and explicitly mark it volatile. Do not delete old user data to make room.25M FP32 raw requires51.2GB; canonical4KiB records require102.4GB; graph degree64 requires6.4GB plus compressed codes. A whole51.2GB raw dataset cannot fit a48GB A6000 before workspace, so use a supported host/out-of-core construction path or independently constructed shards; building a full GPU raw array would be an avoidable OOM.

## Installed cuVS26.02 capabilities

cloudsys02 environment `/home/kec23008/miniconda3/envs/gpu-anns` has cuVS26.02, CAGRA, IVF-PQ, multi-GPU wrappers and tiered_index. At the initial inventory cloudsys01 had no matchingcuVS environment; the isolated26.10 environment above is now installed. NumPy works in `dllm_research`, whereas its environment named `faiss-gpu` currently lacks NumPy. A6000 hardware alone does not establish software readiness.

The Python CAGRA compression documentation advertises pq_bits4..8 and arbitrary pq_dim, but version-matched search source is narrower: `compute_distance_vpq-impl.cuh` has a static assertion requiring8bits, the descriptor selector requires exact PQ bit/length match, and release26.02 generated instances enumerate PQ subvector lengths2 or4. For512dimensions those correspond to PQ256/PQ128. Installed-binary/smoke confirmation is delegated to the protocol agent. A build succeeding for a lower code size would not prove its search kernel is supported. This is a library-version boundary, not an information-theoretic lower bound for all compressed navigation.

Graph degree16/32 is not rejected by the inspected Python parameter setter; source/build/search compatibility and recall still require a small probe. Do not equate the previousPQ128/degree64 footprint with the minimum possible recall-qualified index. Lower code/degree configurations, newer supported kernels or graph-free IVF-PQ remain relevant controls.

At the current apparent512D CAGRA VPQ minimum,25M×(128B code+4B VQ assignment)=3.3GB before graph, codebooks and workspace, exceeding2GiB. Even reducing graph degree cannot fix that specific configuration. Graph32 alone is3.2GB; graph16 alone1.6GB. Generic16B-code+degree16+4B VQ would be2.1GB before all overheads, illustrating why universal non-residency cannot be inferred merely from oldPQ128 measurements.

`tiered_index` is an ANN index plus an incremental brute-force tier, not a documented HBF/CPU↔GPU residency manager. ACE handles out-of-core graph construction; it does not by itself establish out-of-core CAGRA search. Installed Python wrappers do not expose a host-mapped graph placement parameter. Multi-GPU sharding is not equivalent to2GiB single-GPU sequential sharding.

## Genuine external-memory CAGRA controls

### Explicit host-mapped graph: plausible C++ adapter, unvalidated

Installed `cuvs/neighbors/cagra.hpp` provides `update_graph(resources, device_matrix_view)` whose body simply stores `graph_view_=knn_graph`; the host-matrix overload allocates and copies. A `cudaHostAllocMapped` allocation with its CUDA device alias wrapped in a device_matrix_view therefore offers a plausible way to retain original search kernels while placing graph bytes in host memory. This is not yet a demonstrated supported deployment.

Important ownership trap: replacing the graph view on an already loaded owning index does **not** release its old `graph_` allocation. A valid capacity experiment must construct a fresh empty index, attach the external view, attach the same VPQ data, keep the pinned host allocation alive, and count actual GPU allocation peaks. It must not count a hidden old GPU graph as absent.

The compressed `vpq_dataset` stores owning raft::device_matrix objects for codebooks and codes. At25M its codes also exceed2GiB under the apparent native minimum, so graph-only mapping is insufficient. Mapping codes would require a carefully scoped explicit mapped-host RMM allocation resource or a compatible dataset adapter while preserving kernel type assumptions; no direct public nonowning VPQ-code constructor was found. Managed-memory oversubscription is not an acceptable substitute for the strict2GiB budget.

Minimal future probe: small exact same graph/code/query payload, resident versus mapped graph pointer, inspect CUDA pointer attributes/host registration, verify no duplicate owned graph and strict allocator/physical GPU accounting, compare candidate/score/recall distributions with proper input/resource synchronization. Kernel elapsed on mapped graph includes PCIe read stalls; report it as mixed execution, not pure compute. The subsequent tiny mapped-r32-002 probe passed; full-scale testing remains outstanding.

### Sequential official CAGRA shards: explicit orchestration control

A feasible fallback preserves native CAGRA kernels and serially loads independent shard indices under2GiB, searches the same ready B128 queries on every shard, converts shard-local IDs to global IDs, merges candidate distances and refines under the same recall gate. Per-shard recall and candidate limits must be calibrated jointly, with transfer and global merge measured.

A capacity starting point is roughly4M rows/shard for degree64+PQ128: graph+codes+VQ about1.552GB, leaving workspace and a128MiB R512×B128 FP32 raw staging buffer below2GiB in principle.25M needs7shards. Exact legal shard size requires measured serving peak, not this arithmetic. Offline build memory is separate from serving2GiB. Sequential index loading for every B128 window may be expensive; all index migration, metadata, merge and rerank costs must be counted. This is custom orchestration of official kernels, not an existing native cuVS out-of-core API.

A strong graph-free cuVS IVF-PQ control should also be considered if changing the index family is within scope: smaller supported codes may fit the entire compressed dataset under2GiB while computing navigation through centroids. Its recall/working-set feasibility must be calibrated, and cannot be dismissed using CAGRA's current descriptor limitation.
