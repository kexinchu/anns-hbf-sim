# T2I cohort availability audit

Read-only checks on cloudsys01/02 and kexin succeeded. No new candidate generation, fitting or quality evaluation ran. No project Python job was observed on cloud01 or kexin. Cloud02 had two unrelated AgenticOS Python processes and no NVIDIA compute application; do not interrupt them. GPU availability must be rechecked before any later experiment.

The authoritative source is cloud01 `/home/kec23008/docker-sys/OOD-ANNS/data/Text2Image10M/query.10K.fbin`, shape10000×200FP32, SHA `2a520db6f53400df11ccaa758893da6b22cabef9c17f27ac508ffc67d9160fa0`. Existing provenance points to Yandex T2I public queries through the RoarGraph preparation script; this audit does not newly establish the mapping from the local10K subset to the original100K public file. Source-row IDs below refer to the local10K file.

Existing `prepare_t2i.py` deduplicated local public queries, then shuffled their row IDs with seed20261118: first1024 validation, next1024 test, remaining7952 confirmation. Read-only verification found10000 unique public rows, disjoint split memberships, and zero byte-identical query content overlap between confirmation and each of train/validation/test. The32768 train queries came from a separately sampled learn source with all local public contents excluded.

Under cloud01 `/home/kec23008/ivf-shared-layout-2026-11-18/t2i/`:

| File | Rows | SHA256 |
|---|---:|---|
| train_queries.npz |32768|ea3324a819dbf3110b6a191a659cbe472a81717f0c2f1e25ef05206fa87a92b3|
| validation_queries.npz |1024|6981c439227df64533a8328d48130f53c76b0cd3c87e0f74af952d811c6a283d|
| test_queries.npz |1024|212a4fc230945e342e51a12291cae9003d3356f12fc68b5583601523722f2366|
| confirmation_queries.npz |7952|9aa9be07fc50dd0798ed3d098ab648b64ca612ec6f13fd6a738b4e76930ebac9|

Confirmation query-ID array SHA is `eba80ee07ac642e4a1355449e1aa62751d3baa42c831f0f25c55e640fedda11b`. Exact row IDs remain in the remote NPZ; no arbitrary contiguous range should replace them. A bounded search of this project's Python/JSON/log references found confirmation creation and manifest counts, but no consumer. Cloud02's known project files contain no confirmation artifact. This supports an unused cohort within this recorded experiment, not an exhaustive assertion about every process or unrelated project.

Validation has already selected quality/layout configurations. Test has supported repeated evaluation and deliberate oracle fitting. Both are exposed development evidence, not fresh independent qualification for the new joint design. A new holdout can be frozen from the7952 reserved rows before opening candidate/performance results; repeated selection on it would consume that independence. No new subset has been chosen by this audit.

The existing native producer is cloud02 `/home/kec23008/ivf-shared-layout-2026-11-18/profile_gpu_index.py`, taking explicit index/query/nprobe/width/prefix arguments. The index `refine_inputs/ivf4096_pq40.faiss` SHA `ba2151335a307fb3db6c64b323b8f0f6671d00bf202219037e8bffbe38fd3e00` matches cloud01's frozen index. Existing policy is native Faiss1.14.1 IP,nprobe256,R1024,batch128. The generic profiling script runs1/32/128 batches with four passes each; it is not a minimal one-pass extractor. A later extractor must retain query IDs and freeze its source/config before launch. No producer was invoked here.

The7952 query payload is approximately6.36MBFP32; uncompressed R1024 candidate IDs+scores approximately97.71MB. These are shape-derived planning estimates, not measured runtime. Prior train32768 batch128 search took5.992s excluding setup; index loading, serialization, exact raw quality/GT and HBF replay remain separate costs. New exact-GT work, if needed, should be budgeted separately rather than inferred from this producer timing. Existing index and physical maps can be reused; no retraining is needed merely to preserve the current candidate policy.
