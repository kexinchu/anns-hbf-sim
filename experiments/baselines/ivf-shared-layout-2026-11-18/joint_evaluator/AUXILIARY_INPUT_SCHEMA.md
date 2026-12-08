# Frozen auxiliary inputs for FIT_FREEZE_V1

Read-only cloud01 verification passed. No new fit or auxiliary export ran, and the7952 confirmation queries were not read. All paths below are relative to `/home/kec23008/ivf-shared-layout-2026-11-18/` on cloud01.

| Array | Shape/type | File SHA256 | Content SHA256 |
|---|---|---|---|
| `t2i/base_pca_control/base_local_pca.npy` |10,000,000 int32|f518ced28bf31c4d6365e7737566e09750dc22cf52f0a918378786923a6d8e23|8d27f29fd88b5ecf87b6d383712f06e4ed0ea401eb7f28f6dc10c095821e27c6|
| `t2i/base_labels.npy` |10,000,000 int32|b8f2851156b473299916df70e99be56af59a38c2110b2d72ce2df7676af70c8d|835b1e40c0db024fca099fed84fd3318b9e2ba35a65719248137fa0832993791|

Geometry values cover0..1,999,999 with exactly5 records/page. Labels are in0..4095. Content hashes cover contiguous array bytes, excluding NPY headers. Proposed binary exports are headerless little-endian uint32[10,000,000],40,000,000 bytes each. Since verified input values are nonnegative int32 on the little-endian host, these exports have the stated content hashes; a driver must actually verify them after writing. No export is claimed until that check runs. Derive original geometric page members by stable sorting vector IDs by this immutable geometric page map, then reshape to2M×5. Do not derive geometric membership from the trained-bank map or subsequently moved pages.

Existing source provenance: `prepare_t2i.py` builds `base_labels.npy` directly from original IVF4096PQ20 inverted-list IDs and saves the quantizer centroids. `stronger_t2i.py` constructs PQ40 using `faiss.clone_index(old.quantizer)`, preserving the coarse assignment policy. Current frozen PQ40 index SHA is `ba2151335a307fb3db6c64b323b8f0f6671d00bf202219037e8bffbe38fd3e00`. Base-PCA builder manifest binds labels file hash above and centroid file SHA `7571f23add0f80863403c2820fcc3756958fbcd9088ea02b595a4cf656ad851b`. This audit reads stored source/manifests and array integrity; it does not recompute10M vector assignments or retrain an index.

Reusable completed smoke inputs:

- `joint_scale_smoke_v1/map.u32`: PCA **trained-bank** physical map, uint32[10M], SHA `5f966f90249936ae6e74be3668affef5b4a086d91d36712624c71a2b0a9da508`. This is the initial evaluator map, not the geometric proposal map.
- `joint_scale_smoke_v1/queries.u32`: query-major uint32[32768×1024], SHA `8bbacbddacce746a0a7210aee9d497a623a3f4326af1eaa61930454b2e0f4494`.
- Loader example: `joint_evaluator_review_v1/scale_smoke.cpp`, `read(path,count)` verifies exact length and rejects trailing bytes. Header remains the frozen reviewed joint evaluator.

Keep binary exports, raw candidates and maps remote. The fitting wrapper must bind original NPY file hashes, exported content hashes and the generator source before executing the four-source proposal contract. Auxiliary availability is not permission to start a full fit; driver implementation/review/tests remain prerequisites.
