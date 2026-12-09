# Recovered remote inputs

The historical host was reachable after using its full DNS name. Recovery was read-only: no remote file was deleted, no GPU job was started, and no credentials were written to files. This supersedes the initial short-name DNS failure in the first audit.

## Restored identities

- The 10176-row D200 query file matches SHA256 `72fb563a...` from v23.
- The 10M-node, degree-64 graph is exactly 2,560,000,000 bytes and matches SHA256 `485a5964...`; every uint32 neighbor ID was checked to be in `[0,10000000)`. Two 1.28 GB parts concatenate byte-for-byte to the original graph.
- Order/inverse, blockgraph query/GT, train/validation/test arrays and both named layout NPZs were recovered from their original paths. Each file has a remote hash and a verified local hash.
- Both historical static libraries match the previously recorded `350fbc6c...` and `d91f2e8a...` hashes. The HBF object matches `a98443ea...`. A source/runtime snapshot includes project and upstream licenses, a per-file manifest and historical build information.
- The existing remote vector backing's first 8,000,000,000 bytes matches SHA256 `af8347fd...`. The official 1B fbin URL returned the expected 1B-by-200 header using HTTP 206. Full base download from the public URL was not repeated; only the remote existing prefix was rehashed.

The supported `native_mips16.idx` and four frozen PQ/BF16 input files were also retrieved and compared with hashes computed on the original host. The index is not a rebuilt substitute. PQ code count, codebook shape and GT ID ranges were checked; the native index was not loaded by cuVS/CUDA in this audit.

Full hashes, sizes, member paths and URLs are in [recovered-search-inputs.json](../../../manifests/recovered-search-inputs.json). Raw recovered archives and graph parts are retained locally under `artifacts/recovered-remote-20261208/`; the original remote files remain untouched. GitHub download verification is recorded separately from remote/local recovery.

## Portable retrieval

From the repository root, use new directories and enough disk (allow at least 15 GB for all inputs plus builds and experiment outputs):

```sh
python scripts/curation/fetch_search_inputs.py --group search-layout --out artifacts/search-layout
python scripts/curation/fetch_search_inputs.py --group runtime --out artifacts/historical-runtime
python scripts/curation/fetch_search_inputs.py --group graph --out artifacts/graph
python scripts/curation/fetch_search_inputs.py --group base --out artifacts/base
python scripts/curation/fetch_search_inputs.py --group native-index --out artifacts/native-index
python scripts/curation/fetch_search_inputs.py --group blockgraph-pq --out artifacts/blockgraph-pq
```

Graph parts are concatenated while downloading; each part and the combined graph are hashed. Base retrieval uses exactly official bytes 8–8000000007, omitting the fbin header, and verifies the frozen prefix hash. A server that ignores the Range request is rejected before reading its full body. The fetcher refuses existing output directories and insufficient free disk. Interrupted or failed fetches have no `VERIFIED.json` success marker.

For network verification without retaining another multi-GB copy:

```sh
python scripts/curation/fetch_search_inputs.py --group graph --verify-only
```

Archive files unpack under `files/` preserving the stored relative source paths, e.g. `files/home/kec23008/hbf-blockgraph-2026-11-24/order.u32`. Runtime sources unpack under `files/simulator/`; the 10M graph is `graph.u32`, and vector prefix is `base10m.f32`. Frozen scripts may still need explicit path mapping; their original source bytes were not silently edited.

The original `gpu.cu` was also recovered: its full SHA256 matches the historical `c8f2683a...` value. It is restored at `experiments/layout/hbf-blockgraph-2026-11-24/gpu.cu`; the conflicting old local copy remains in the artifact archive. No CUDA execution was performed.

## What this still does not prove

Finding byte-identical libraries does not prove the recovered source snapshot rebuilds those binaries. No historical Linux/CUDA rebuild, GPU full search, or heavy 10M layout rerun was performed. Faiss headers, CUDA/cuVS environment, other native index/PQ variants, and source provenance conflicts outside this selected recovery remain separate checks. The known gpu.cu conflict is resolved by the byte-identical recovered file, but that is not a CUDA rebuild test. Query/split file identity does not establish an official benchmark query distribution. Hardware timing calibration remains false.

The local disk cannot hold another 8 GB vector prefix plus the build and other artifacts. The base is therefore a tested URL/range contract and a verified remote prefix identity, not a completed local full-data download. No synthetic substitute or rebuilt graph was used.

## Completed public-download checks

The search-layout archive (10 members), runtime snapshot (1,272 members), PQ archive (4 members), both graph parts and the supported native index were downloaded from GitHub and hash-verified. Archive members were individually checked after extraction. Graph/native verification streamed into hash sinks to avoid retaining redundant multi-GB copies. These are actual download checks, not just upload receipts. See the `*-download-validation.json` files and [summary](remote-recovery-summary.json).
