# Native control: preparation and read-only inventory

Date: 2026-12-03. All inventory below was rechecked on cloudsys02; no GPU benchmark or index build has yet been launched by this agent.

## Hardware guard

- GPU0 UUID GPU-513bd779-a9a3-bcfc-e831-b41f91b87b80 was occupied by PID1516184 TierAgentMem (about15GB). Do not use it.
- GPU1 UUID GPU-474505f8-4b3d-0ba7-65de-8014425baee0 was initially idle, then occupied by PID1532891 `scripts/block_pq_latency.py` in `/tmp/anns-cagra-closure-20261202`; after it exited PID1554599 `scripts/block_pq_latency.py --wire` took over. No free window is claimed based on low memory use. Root requested ten-minute checks/explicit coordination; nothing is queued to start silently.

## Existing compatible data

- LAION10M raw squared L2: `/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin`, 10004480×512 FP32, 8-byte header.
- Query: `/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin`.
- Original coupled graph record: `/dev/shm/hbf-diskann-kec23008-20261123/laion_unique_disk.index`, about39GiB.
- PQ256: `/home/kec23008/hbf-diskann-2026-11-23/laion256_pq_compressed.bin` and `_pivots.bin`.
- Old exact GT `/home/kec23008/hbf-diskann-2026-11-23/exact_l2_ids.npy` has shape(4608,10), so does not cover the new test window.
- New protocol: cache training[0,4096), calibration[4096,4608), test[4608,8704). None of this agent's new calibration/test measurements have run.
- Text2Image old 10M data/graph/PQ/native_mips16.idx still exist but are a different metric/dimension/corpus; do not mix them into LAION comparisons.

## Official native CAGRA

- Installed cuVS26.02.00 exposes `from_graph(graph,dataset,metric,resources)` but no compression argument and no exported update_dataset; current online docs describe newer interfaces. Existing graph cannot be assumed recompressible through installed Python API.
- Existing LAION official index `hbf-architecture-minimal-2026-11-24/shared/cagra-native-vpq256/index.bin`: PQ256, degree64, 5166507008 bytes resident after raw release; does not fit4GiB. It was evaluated under8GiB, not4GiB.
- Prepared `cagra_control.py` builds fresh official PQ128/degree64 using rawL2. Offline build budget44GiB; separate calibration process uses RMM4GiB hard limit, context reported separately. Guard refuses any foreign GPU1 context. Calibration candidate outputs evaluated only on4096:4608; qualification mean recall>=.965 with lower95 retained. No test execution branch.
- `extend_gt.py` prepares new test GT via exhaustive GPU FP32 flat top100 and CPU FP64 rerank; appends to old rows producing `exact_l2_ids_8704.npy`. No candidate-quality evaluation on test queries. Not yet run.

## Native GustANN implementation

Frozen source: `/home/kec23008/hbf-architecture-minimal-2026-11-24/b/revisions/formal-affinity-v4/src`.

New isolated build: `/home/kec23008/hbf-nav-residency-2026-12-03/native/`.
`build_remote.sh` was executed remotely with NVCC/C++ only and succeeded. Result `driver` SHA256:
`029968e9e5ebf8afd57f1816b943655f0a57c4dc65077e703b14667449bded50`.
Includes partial adjacency cache, independent deferred raw refinement, optional data-ready CUDA events, hard-budget alias. This is compile evidence, not runtime correctness or performance evidence.

Static review confirmed explicit partial miss fallback, adjacency-hit row path, packed raw pages excluded from adjacency hits, and expanded-node recording for deferred refinement. Runtime exact-path tests remain required.

## Important comparison limits

- Current ordinary page cache is training-static; it is not dynamic LRU.
- Canonical4KiB navigation misses carry2KiB raw payload plus260B adjacency. Deferred-raw mode may later request raw again. A stronger ordinary baseline can separate/pack adjacency pages; avoid calling static whole-record cache the strongest possible memory organization.
- Current BC_NAV_PREFIX uses a resident small graph only for initial entry selection, not continuing macro navigation. No prepared nav_index/nav_index.data/map.txt was found by the read-only search.
- GPU event stage sums across contexts can overlap. Do not call sums device-active union time.
