# Official compressed-search support audit

2026-12-03; all installed-library checks performed by remote CPU on cloudsys02. No inference from Python documentation alone.

Installed conda packages: cuvs/libcuvs/libcuvs-headers26.02.00, build260204_a2f5a8b7. `nm -D -C /home/kec23008/miniconda3/envs/gpu-anns/lib/libcuvs.so` filtered by `vpq_descriptor_spec<` produces only metric0, pq_bits8, pq_len2/4, block dimensions128/256/512. Thus the actual binary agrees with pinned26.02 source; D512 code dimensions256/128 have registered descriptors. Absence of another exported descriptor plus registry source is strong support evidence, but search smoke is the runtime check. Graph degree is not this template parameter; it cannot be inferred from these symbols.

Official latest release API returned [v26.10.00](https://github.com/NVIDIA/cuvs/releases/tag/v26.10.00). Official PyPI `pip index versions cuvs-cu12` lists26.10.0. The pinned [descriptor matrix](https://github.com/NVIDIA/cuvs/blob/v26.10.00/cpp/src/neighbors/detail/cagra/compute_distance_vpq_matrix.json) includes dim512/pq_len8 and pq_bits8, with F16 and E5M2 internal shared-memory alternatives. That admits PQ64 as an official-source candidate; it is not legitimate to declare128bytes the current official minimum. The installed26.02 environment is retained unchanged. A new26.10 environment and real-data smoke are being prepared separately on cloudsys01.

`smoke_support.py` builds one real65536-vector D512 subset per configuration, then separately loads and searches under a2GiB allocator limit. Fresh60second idle preflight and continuing foreign-context checks are mandatory. Build memory limit16GiB is explicit and separate. Source training text query rows0:8 are used for CPU FP64 exact-subset diagnostics; this is not calibration or full-corpus recall. Degree32 first, then4/8/16; unsupported build/search states are retained. Search uses input-stream synchronization, Resources.sync before consumption, and official invalid sentinel checks. This is a support probe, not a full25M serving-capacity result. Physical allocation sampling is not exhaustive for transient non-RMM allocations.

The script remains one configuration per process to retain crashes and avoid poisoned CUDA contexts. An isolated directory per degree is required. The caller supplies an explicitly authorized GPU window. No local numerical execution is permitted.

Actual26.10 Python API removed CompressionParams. First R32 attempt failed before build and is preserved. Revised v2 uses PQDatasetParams, make_device_pq_dataset, and cagra.update_dataset after constructing the graph. Quantized Dataset serialization no longer follows old index.save behavior. The v2 support smoke runs build, raw-drop and search in one process under2GiB for the entire small sample, records build peak separately, and does not claim a full-corpus2GiB serving result. All queries are the preserved original LAION10M query.10k.fbin training0:8, not text26.

Runtime correction and initial evidence: cuVS26.10 also changes load to `load(index, filename, out_dataset=None)` returning no new index. V3 was stopped after static discovery, not treated as algorithm failure. V4 uses `Index(); load(index,path); update_dataset(index,pq_dataset)`, audited against installed signatures and independently reviewed. Graph-only serialization and destruction of the old raw index releases a retained raw-buffer reference: R32 small-sample residency changes from147,197,952 to12,980,224 bytes. R32 and R4 have both completed actual build+PQ64 search successfully on A6000. Hence a mandatory minimum degree32 is disproved for this API. A25M complete low-degree index must be evaluated rather than excluded by an invented degree constraint. Small-query support recalls are diagnostic only, not quality eligibility.

## Completed remote support results

All four degree32/4/8/16 PQ64 configurations completed real65536-vector build+search on cloudsys01 GPU1 with cuVS26.10.00. Every call used installed-version signatures. Actual installed cagra.pyx:934 returns `(distances, neighbors)`; a current web example reversing that order must not override runtime evidence. The paired diagnostic explicitly checks returned float32 distances and uint32 IDs.

Independent paired support diagnosis, same R32 raw graph, original query training rows0:8, itopk1024, width1, exact original-vector FP32 refinement:

| Representation | Candidate K | FP64 exact-subset recall@10 after refinement |
|---|---:|---:|
| Raw |512|1.0000|
| Raw |1024|1.0000|
| PQ64 |512|0.5625|
| PQ64 |1024|0.7625|

Same-candidate GPU/CPU FP32 squared-L2 distance validation passed for all four cases; maximum absolute difference2.384185791015625e-7. PQ64/1024 per-query recalls were0.6,0.9,0.9,0.8,0.9,1.0,0.1,0.9. This demonstrates execution support, not adequate quality. The small VQ128,10-iteration,10%-training quantizer and eight queries are not the main calibration protocol. No representation is excluded from the full experiment on these diagnostics alone. Search semantics or quantization quality still merit inspection before qualifying a large deployment; successful exact refinement cannot prove approximate PQ scoring is correct.

Paired diagnostic compressed residency after releasing raw ownership:12,996,608 bytes; peak over the entire small build/search process285,229,056 bytes. Neither is a32M capacity measurement. Raw construction, quantizer construction, and search are included in this support peak; do not mislabel it as standalone serving peak. GPU event/profiler timing was not collected, and support wall timings are not performance results.

Artifacts under `cuvs-support/evidence/`: r32.json,r4.json,r8.json,r16.json,quality-r32-001.json. Original remote paths and query/config details are embedded in those files. Installation/API/failure logs are in cloudsys01 `/home/kec23008/hbf-nav-budget2g-2026-12-03/cuvs-support/`. The isolated environment is volatile `/dev/shm/hbf-nav-budget2g-kec23008-20261203/cuvs2610`; package freeze and actually loaded library paths are preserved in the remote support directory. All support GPU work has finished; GPU1 was explicitly handed back to nav_assets for the separately authorized mapped-graph probe.
