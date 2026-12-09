# Remaining input gaps

This is a dependency inventory, not permission to delete the corresponding originals. No new A6000 experiment was run for this audit.

| Study | Concrete missing closure from a Git clone | Recovery status |
|---|---|---|
| live-v1 CPU addressed replay | B2-*.json, protocol, C2/C3 models, C4 records | Restored as 324 hashed JSON members in release `repro-inputs-20261208`; vectors/GT are not needed for this replay |
| Historical B1/B8 causal audit | Saved checkpoints, ledger, waves and exact v23 reference result files | Restored as 158 hashed JSONL members in the same Release; raw full-search runtime closure remains separate |
| Layout 10M | train.npy, validation.npy, test.npy, layout_graph_bnp.npz, layout_train_paths.npz; graph.u32; exact vector prefix; query split provenance | Source code and input metadata retained; full frozen inputs are not in the local curated input set. Remote existence not verified in this audit |
| blockgraph | Historical gpu.cu identity; graph.u32, order.u32, inverse.u32, native_mips16.idx, queries.npy, gt.npz, PQ/centroid inputs | gpu.cu differs from recorded historical hash; current GPU source must not silently replace it. Dataset and source closure remain unresolved |
| Prefetch v21–v23 | 10M D200 vector prefix, frozen graph/order/inverse, 10176-row queries.f32, exact backend/library source closure, CUDA/Faiss headers/environment | Local archives retain paths/features/ledgers, but not the complete search input/runtime closure; query trace alone is not sufficient for search reproduction |
| Retry v4 | Additional traces.jsonl at the recorded remote /dev/shm path | Not recovered locally; earlier raw archive is not equivalent |
| Layout latency v1/v2 and prefetch | Historical libhbf_eventlab.a and libanns_hbm.a source/build identity plus hbf_device.o source closure | Current bootstrap builds are verified for current simulator tests, not asserted identical to old Linux measurement libraries |
| GPU pageflow/resident/cache studies | Frozen vectors, graph/layout/GT/PQ/index files, CUDA/CuPy/cuVS/Faiss environment and GPU-specific build commands | Per-study metadata retained; no complete installable/re-executed GPU environment validated here |
| 25M/32M and native baselines | Large backing datasets, frozen indices and baseline-specific build/data contracts | Metadata/code retained; incomplete public file closure remains documented in baselines/DEPENDENCIES.md |

Local-only archives and binaries remain under `artifacts/research/`, and original raw-data sources are not deleted. Their names/hashes are already recorded in `manifests/research-assets.jsonl`. A public path or hash is not a downloadable artifact until an actual asset has been published and retrieved successfully.

No replacement random dataset, rebuilt-but-different graph, fabricated zero-cost model, or current library was substituted to make a historical result pass. Further full-search recovery requires recovering these exact inputs, or explicitly defining a new experiment with new input identities.

## Remote recovery update

After the initial short-name resolution failure, the user supplied the fully qualified host. SSH succeeded using existing authentication; no password was placed in files, commands or Git.

The previously missing 10176-row query file, 2.56 GB frozen graph, order/inverse, blockgraph queries/GT, all five named layout train/split/layout files, and both historical libraries were found. Graph, query and library hashes match their old records. Ten query/layout input files and a 1,272-member licensed source/runtime snapshot were recovered, plus the graph in two 1.28 GB parts. The supported native_mips16 index, four PQ/BF16 input files, and the historical hash-matching gpu.cu were recovered in the same follow-up. See [remote-input recovery](REMOTE_RECOVERY.md) for actual download verification and precise remaining boundaries. The older rows above describe the initial clone gaps; they are not claims that these recovered files remain absent.

The 20 GB vector backing also exists remotely. Its first 8 GB matches the historical 10M prefix SHA256. The official URL honors byte-range requests; a portable fetcher specifies bytes 8 through 8000000007 and verifies the whole prefix hash. This machine does not have enough free disk to retain and rerun that prefix, so no full local 10M/GPU reproduction is claimed.
