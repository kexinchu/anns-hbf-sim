# Current execution state

The six1536MiB-placement arms have completed independent32M serving tests; results and remaining work are detailed below. All numerical work is remote on cloudsys01; old experiment directories and environments remain unchanged. Historical calibration decisions are retained to explain rejected configurations.

## Current checkpoint (supersedes historical pending statements below)

2026-12-04 final execution update: the clean-window guard passed at04:32 EST after external tasks naturally ended. All four frozen1792MiB-placement tests (4096×3 each) completed with no foreign GPU contexts; official frozen IP48 IVF-PQ then completed4096×3 in the same reserved sequence. Both independent audits passed. Median sums of32 B128 service times: joint17.0333s, code17.3774s, raw21.8688s, adjacency22.5621s; IP48 control246.8857s. These are CPU/PCIe endpoints, not HBF latency or uninterrupted throughput. See HBF_CONDITIONAL_FINDINGS.md and the final audit artifacts. Earlier waiting/pending entries below are historical. Final persistent-output supplement004 is COMPLETE:527 files,3,042,776,098 stored bytes, all compressed candidate files round-trip SHA verified; manifest SHA b816debf9792a0146432c36869b195dca3fd4e76e7078c08126ce05868969e0a. It includes both final tests and independent audit outputs. Original sources remain intact and the8GiB free-space floor was preserved. No GPU experiment or waiting supervisor remains active.

2026-12-04 update: the user explicitly requested waiting for the current tasks to finish and then using the GPUs for the remaining experiments. Clean-window monitoring is being resumed; no external job may be interrupted. A fresh check showed both GPUs busy, so prior GPU1-idle observations no longer apply. Frozen1792 tests must precede frozen IVF tests, with resource and source guards rechecked.

- Complete: 32M data/GT, six common1536MiB-placement independent tests (4096 queries ×3), output and duplicate-query sensitivity audits, four per-layout logical-access traces, conditional sense replay, and separate Nsight diagnostics.
- Complete: four1792MiB-placement calibration gates and official IVF-PQ IP48 calibration at the same recall floor and device budget. Their independent tests remain pending a clean server window; no calibration timing is a final comparison.
- Complete: persistent main archive001 (2365 files, 38.059GB stored) with verified hashes and four compressed held-out traces. Supplemental003 contains the IVF profile; supplemental002 is explicitly incomplete as a whole, although both calibration subsets were verified. Original scratch artifacts were retained. Large raw vectors remain reconstructible from retained source data rather than duplicated into the archive.
- Resource blocker: other users' GPU0 contexts were confirmed as three persistent `vllm serve` services, with no visible automatic termination. GPU1 availability alone does not guarantee comparable CPU/PCIe endpoint timing. A clean window was requested from the user; the coordinator requested shutdown of its own waiting supervisor, with all frozen runners retained for resumption. No other user's job was interrupted. On resumption, run1792 followed by frozen IVF tests after the clean-window guard.
- Not established: a truly pruned navigation-graph comparison, pure-compute versus remote-stall decomposition inside the fused navigation kernel, or causal HBF end-to-end latency. See HBF_CONDITIONAL_FINDINGS.md for the evidence boundaries.

## Historical execution log

First full32M calibration qualification: `cal32m-pq128-codeheavy-l2048-k1024-up_to-001`, official MULTI_CTA, graph32/PQ128, L2048, K1024, all valid candidates up to1024 refined, width4 (effective64 CTAs). Three calibration recalls .9662109375/.965625/.9671875 pass .965. Shared allocation peak1,771,964,928B; sampled physical delta1,803,550,720B; pinned-host peak6,847,463,424B. This is uniform code-heavy calibration, not independent-test generalization or a performance win. Parameters now feed real training-trace collection and learned-placement calibration.

Superseding calibration decision: learned code-heavy L2048 failed the predeclared per-repetition gate (.96484375/.965234375/.9671875); no repeated-run selection or test tuning. The common L4096 uniform configuration passed .97265625/.9732421875/.9728515625, shared peak1,790,839,296B. New L4096 training capture/LFU is required; the completed L2048 trace and six learned layouts remain archived as rejected-calibration evidence. No independent test has run yet.

Later completed: all six L4096 trained allocations passed calibration and the full4096-query independent test, three repetitions each. Independent CPU audit covered73,728 query instances with zero top10-set mismatches against candidate-set FP64 refinement. Test recall range .972534–.972974. Median sum of32 complete B128 services: code-heavy18.654s, nav-heavy23.448s, navigation-balanced21.305s, balanced21.627s, raw-heavy21.916s, joint-LFU19.493s. This is CPU-backed/PCIe measurement, not HBF and not uninterrupted4096-query loop wall. Per-repetition CSV is saved locally under evidence/per_rep.csv. The common placement quota is1536MiB under a2GiB total upper bound; a separately frozen1792MiB sensitivity is in progress.

Three separate first-heldout-batch Nsight captures completed (code/nav/raw) and were copied to evidence/profiles. They show navigation GPU kernel unions317.1/442.2/446.7ms, data-ready refinement kernels about.394ms and exact-topk kernels about.128ms. Host gather and initial launch/profiler costs vary substantially; these single cold-first-batch profiles must not replace full-test timing or be subtracted to infer pure navigation compute.

Resource change: external user VLLM GPU0 processes appeared after the completed primary test window. No external process was stopped. Additional formal timing waits; quality and trace work can continue onGPU1. Exact known current-process start times were checked against primary test completion, but do not prove absence of every historical short-lived task.

IVF-PQ32 L2 diagnosis: official output interfaces, global IDs, stored versus freshly encoded PQ codes and reconstructed approximate scores were independently verified. At calibration nprobe8192, approximate-score ranking still lost most true neighbors despite high coarse-list coverage. Candidate reconstructions show norm shrinkage; the low-quality configuration is not accepted as the strongest IVF baseline. Higher PQ rate and official inner-product candidate generation with unchanged FP32 L2 refinement/GT are being tested.

## Fixed main dataset

- 32,000,000 real LAION image embeddings, D512, raw squared L2.
- `/dev/shm/hbf-nav-budget2g-kec23008-20261203/laion32m.fbin`, 65,536,000,008 bytes.
- SHA256 `a2a7136cd2995ea58d3ee18c1e8dbf379e7300e373f2ea4731bab297803d7b4b`.
- `dataset32m_manifest.json` binds every source range. The old 10,004,480 vectors are an exact prefix; unused original shard rows and officially downloaded shards26..32 supply the extension, with no synthetic duplication.
- Historical query10k bytes unchanged, SHA256 `03f309697b65be79f8bfd11433691ad5339d18f425ab3b06835101c98e70d16b`.
- Train0:4096, calibration4096:4608, test4608:8704. Ground truth must be recomputed over32M.
- A full FP32→FP16→FP32 audit passed. Offline build input `laion32m.fp16.bin`, 32,768,000,008 bytes, SHA256 `5b542c81da87071ee59c3d8bd1d67c194b0b07396fdf817f0a714a7af57b7917`. FP32 remains the original refinement/GT representation.

## Resource contract

- Serving algorithm GPU cap2GiB, all cache physical pages, codebooks, metadata, workspaces and staging under one ledger; context separately reported.
- Common host-pinned cap16GiB, sufficient for explicit host-backed graph+codes; no managed-memory oversubscription substitute.
- Offline build cap44GiB is separate, never an eligible serving result.
- Large artifacts and new cuVS26.10 environment are in new volatile `/dev/shm`; cloudsys02 root/home is full and must not receive new large writes. No old data is deleted.

## Verified support, not full-scale qualification

- Isolated cuVS26.10.00 supports D512 PQ64 and degrees4/8/16/32 in actual tiny A6000 searches. Small support recall is not a32M quality result.
- Actual installed search returns `(distances, neighbors)` despite a newer web example showing reverse order. New save/load signatures differ from26.02; installed signatures and return dtypes were checked.
- PQ64 data layout measured in native export: N×68 uint8 bytes, including4B VQ assignment; VQ4096×512 FP16, PQ256×8 FP16. Thus32M code payload alone is2.176GB, already over2GiB for this official representation family, before graph/workspace. This is not a universal compression lower bound.
- Official kernels successfully searched an explicitly host-mapped tiny graph with separately accounted device/host memory.
- CUDA VMM host-NUMA/device mixed mappings passed actual GPU reads with no managed memory. Minimum physical granularity is2MiB. HBF read-page modeling remains4KiB; these must not be conflated.
- IVF-PQ32 build/extend/save/fresh-load/search API support passed, with actual int64 IDs. Full-scale quality and budget remain untested.

## Agents and current ownership

- nav_assets: complete data and offline graph/PQ preparation; implementing shared-ledger C ABI plus Python serving, raw4KiB cache and code/graph2MiB placement. GPU1 allocated to correctness/quality gates; no official timing while other offline workloads run.
- nav_prior_art: GT completed and GPU0 released; independent serving/allocation/source audit role. Old Faiss startup failed to make progress and remains preserved; official cuVS exhaustive FP32 replacement passed CPU tiny checks, full scan and three full-corpus FP64 tie audits.
- nav_protocol: GPU0 official IVF-PQ32 offline build family and CPU trace-library build. Shared VMM ledger and tiny support gates passed. Full trained-trace collection and independent test remain pending.

## Completed GT

`gt32m_cuvs/strict_gt_ids_8704.npy`, int64[8704,10], SHA256 `06c07a418828042c98906f2fcb21234e505c16ced271ee2fef2077dff6b71599`.
`gt_manifest.json` SHA256 `0497268ec392ba921cf50e11cef48f88595b5d1b428f939b1a8f0e0b62f59d2e`.
All split validations passed. Method: exhaustive official FP32 top100 plus FP64 candidate rerank; three flagged queries received full-corpus FP64 scans. This is not full-FP64 certification for every query. Small GT and metadata are durably backed up under the task home directory.

## Initial required-work checklist (historical; current status above)

1. Completed: audited32M GT and official graph32/PQ64/PQ128 artifacts. Official IVF-PQ32/nlist16384 also saved and fresh-loaded under2GiB; nlist65536 build is being checked. Neither is quality-qualified yet.
2. Validate fresh serving reconstruction, mixed-placement budget and output semantics.
3. Implement code-heavy, navigation-heavy and ordinary page-cache allocations; the page-cache comparison must explicitly include terminal raw pages. Graph/code-only VMM is partial, not completion of the three-way comparison. Fine-grained4KiB packed GPU cache is a separate capability not covered by2MiB VMM.
4. Calibrate strong compatible cuVS controls, including IVF-PQ if feasible, without assuming short-code support means recall qualification.
5. Freeze configurations and evaluate original independent queries. Separate data-ready compute, mixed remote-memory kernel execution, supply wait and complete CPU/PCIe endpoint. Preserve a profiler timeline rather than summing overlapping spans.
6. HBF3TB/s remains a conditional model with explicit sense/bank/queue/overlap assumptions. Without a validated causal timeline, report work bounds and expose missing latency evidence.

## Recent correctness and causality findings

The pinned-buffer asynchronous reuse race was repaired. Fresh B128/R1024 vector-feed tests passed CPU distance/order checks across four refinement chunks with forced cache hits/misses. The page-feed counterpart is pending. These tests establish correctness, not full32M recall or serving speed. Physical device allocation above the shared ledger must be reconciled or conservatively reserved before a2GiB performance claim.

The current24B cuVS trace records query, CTA, local round, event type and node. MULTI_CTA rounds are not query-wide barriers; CTAs share a traversed hash table and atomic competition may alter paths when memory latency changes. Thus this trace alone does not establish a causal HBF endpoint. Frozen-order sense/bank work diagnostics must carry this limitation. A SINGLE_CTA diagnostic may simplify causality but must not replace the strongest official multi-CTA performance control.
