# Persistence plan and execution status

The parent authorized archival during the external GPU0 workload on December 3, while formal timing was paused. Main archive `/home/kec23008/hbf-nav-budget2g-persistent-2026-12-03-001` is complete for its amended selection:2271 files,76,840,626,729 original bytes and37,040,920,570 archived bytes. All four heldout arms contain33 verified compressed event files each, including warmup. Its current manifest SHA256 is `fb901449e4a0fa073c9ca9478e747e31a55401a59b0d098fd7f53f22a07ef235`; `journal.jsonl` contains source/archive hashes and restore paths. The worker maintained an8GiB free-space reserve. Omitted optional artifacts are explicitly listed; completion does not mean the entire scratch tree is durable.

Supplement `...-002` contains both completed IP48 cal32/cal48 subtrees,16 verified files each. Its whole-operation manifest remains incomplete because a subsequent profiler completion-schema lookup failed; `completed_subsets.json` separately verifies the two calibration subtrees are fully covered. Fresh supplement `...-003` completed15 files for the profiler's actual `complete.json`/`run/summary.json` schema, Nsight report, SQLite and updated analyzer. Earlier failures remain preserved.

Final supplement `/home/kec23008/hbf-nav-budget2g-persistent-2026-12-04-004` completed527 files, including all1792MiB four-arm and IP48 independent-test outputs plus their independent audits. Its3,833,631,701 original bytes occupy3,042,776,098 stored bytes after lossless candidate-NPZ compression. Each compressed file passed decompressed SHA verification. Manifest SHA256: `b816debf9792a0146432c36869b195dca3fd4e76e7078c08126ce05868969e0a`. The initial reserve-guard failure is preserved as `manifest.before-resume.json`; resumption reverified source and archive SHA for previously copied files. Available durable space at completion was8,823,283,712 bytes, above the8GiB reserve. No source experimental file was deleted.

For restoration, use each journal record's `compression` and `restore_relative`: copy `none` files unchanged, or decompress `zstd3_single_thread` files with `zstd -dc` to a fresh destination. Verify restored size against `source_bytes` and SHA256 against `source_sha256` before use. `archive_sha256` authenticates the stored compressed file separately. Never overwrite an existing experimental artifact during restoration. Check the final manifest's `complete` flag and file list rather than inferring completeness from directory existence.

The parent authorized two space-saving amendments: omit the bounded-failed PQ64 code payload and training event binaries, and omit the redundant `graph32/graph.cagra` archive copy. Original scratch files remain untouched; metadata, training counts/layouts, exact graph matrix and PQ128 books/codes remain archived. Both the original serialization SHA and archived graph-matrix SHA were verified before removing only the newly created redundant copy. `omitted_optional.json` and the amended plan identify every omission.

A later authorized amendment removed94 newly copied `home-source/ivfpq32m` NPZ/NPY snapshot duplicates, freeing1,018,307,022 bytes for final independent-test evidence. Every original already-durable home file and its archive copy were individually SHA-verified identical first; the original home files, metadata and source were retained. The pre-amendment manifest is preserved as `manifest.before-durable-duplicate-prune.json`; its earlier published SHA was `0f52665a59778b32e8dbfbc7899bd77b65cd28680df3f77da61e9656d089cb0d`. `durable_duplicate_prune.json` records each retained original and omission.

Operational graph restoration uses the already-tested `native-bridge/serve_endpoint_bridge.cpp` `nav_create` path: read `graph.matrix`, `vq.matrix`, `pq.matrix`, and `codes.matrix`, construct the official `device_vpq_dataset` owner and `device_pq_index`, and run the frozen endpoint with restored directory arguments. This does not rebuild the graph. `offline_builder.cpp` records the original official `cagra::serialize(..., include_dataset=false)` export call; byte-identical regeneration of that optional interchange file has not been separately validated and is not required by the serving pipeline.

Do not copy the65GB FP32 raw corpus, do not remove old files, and do not start hashing/compression/copying while formal timing is active. Recheck `/home` free space immediately before archival; the earlier estimate of50GB is not an allocation guarantee. Use a fresh destination and retain source-to-destination path/hash mappings.

Priority1, exact artifacts and provenance:

- `native-build-001/graph32/`: graph.matrix, graph.cagra, build/artifact manifests. The matrix is the actual native bridge input; graph-only cuVS serialization is retained as a separate official interchange artifact.
- `native-pq128-001/pq128/` and its parent identity/build logs: exact VQ/PQ books and32M code matrix.
- Final qualified IVF index and build/source/quality manifests, if qualification succeeds; its location is selected by evidence, not by simply copying the most recent failed index.
- Remote home source tree, custom shared libraries, local frozen endpoint copies in output directories, compiler logs, environment package/version lock and library identities.
- Complete cal/test outputs, failed-result evidence, independent audits, gate/configuration manifests, summaries and counters for both1536 and1792MiB placements.
- Native Nsight reports, exported SQLite/CSV/phase analysis and run/source identities.
- `gt32m_cuvs/`, dataset32M/source-order/prefix/FP16-roundtrip manifests, original unchanged query bytes or its durable-home reference.
- Official downloaded shards26..32 and their HTTP/header/SHA records. Earlier source shards already exist in home. Together these reconstruct the real32M corpus in the declared order.

Priority2, retain if verified remaining capacity permits:

- PQ64 artifact and its bounded failed quality evidence; tiny reconstruction/correctness fixtures.
- Complete training and heldout trace binaries. Compress with low-thread zstd only after timing. Preserve each original binary SHA from trace manifests, compressed SHA/size, source path and decompression verification result. Do not delete the originals after compression.

An archive copy must verify destination bytes/hash before marking complete. For large files, stage a fresh `.partial` target and rename only after successful verification. On insufficient disk or interruption, leave the new archive incomplete and retain all original evidence. No existing experiment directory is overwritten.

The current raw corpus, indices and most traces under `/dev/shm/hbf-nav-budget2g-kec23008-20261203` remain volatile until this plan is executed and verified. Small local evidence copies are already under `evidence/trained-test-l4096/` and `evidence/trained-cal-l4096/`.
