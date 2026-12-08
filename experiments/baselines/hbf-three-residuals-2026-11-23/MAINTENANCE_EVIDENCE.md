# E/F/H/G maintenance evidence audit and native capture

2026-11-23. **A real native update/search trace now exists, but no reproducible duplicate-copy, persistent-hotspot, or isolation residual has yet been established.** This is “cannot yet validate,” not exclusion of the mechanisms. No HBF timings, GPU job, new FTL or controller were run. All new files are under this directory or the isolated remote `/home/kec23008/hbf-three-residuals-20261123-maintenance`.

## 1. Completed bounded native capture

After auditing existing artifacts, I used the available genuine SIFT vectors to execute a small constructed workload in the native AsterVec engine on cloudsys02. Constructing operation order is legitimate benchmark design; the captured operations and responses are actual execution events, not fabricated replay events. This workload does not claim production arrival timing or a representative popularity distribution.

| Item | Observed artifact or result |
|---|---|
| Native engine | Official `aster-vec==0.2.2` CPython 3.12 Linux binary wheel, installed only in isolated `python_pkgs/` |
| Binary SHA256 | `7ce2043153ac28fd58b1b233aa8fc8105920f36d7dfd595ffddd67c14906ddb0` |
| Input | SIFT train rows `[0,20000)` initially; insert/replacement rows from `[100000,100096)`; original test rows `[0,32)` |
| Execution | Native bulk build, 64 inserts, 32 deletions, 32 vector replacements, 224 queries, flush and close |
| Order | Two epochs, each 32 inserts, 16 deletes, 16 updates; 32 queries after build and after each mutation phase |
| Trace | 720 monotonic, sequentially numbered events; 128 acknowledged mutation versions; 7 evaluated states |
| Quality | Mean recall@10 `0.9928571428571429`; phase means `0.990625–0.99375`; no returned inactive/deleted IDs |
| Independent audit | Recomputed current-state exact top-10 in FP64; no disagreement with saved ground truth; verified per-operation input-vector hashes, version progression, active-ID/row hashes and recall |
| Resources | CPU affinity `{0,1}`, native build threads 2; block cache 8 MiB, 256 vector-cache pages, edge-cache setting 10,000, vector slot capacity 21,000; observed snapshot peak RSS 112,180 KiB |
| File footprint | Initial snapshot 8,208,495 bytes; final flushed snapshot 8,364,138 bytes |
| Native counters | Final `tombstones=64`, `updated_real_ids=32`, `total_inserts_ever=96`; initial bulk-loaded vectors are not included in that insert counter |

`native_evidence/native_capture_20k/events.jsonl` retains each operation begin/ack, logical ID, prior/new source row and input vector hash; queries retain returned IDs/distances, exact active-state IDs and recall. Eight snapshots retain filenames/sizes, native tombstone counters, process I/O and peak RSS. `manifest.json` freezes all exposed options and binary/input/script hashes. The engine statistics log exists but is empty: enabling that option did not provide record-level copy events in this wheel.

The Python wrapper's dataset version is an **audit version**, not engine MVCC or a whole-graph atomic snapshot. The run tests serial read-after-ack behavior and live-set membership. It does not test concurrent update isolation, publication races or crash durability. Cache settings are not a hard total-memory cap; `db_target_size` is not a measured consumption or a resource guarantee. At 20k this is an instrumentation/correctness fixture, not an out-of-core performance workload.

Raw archive: `native_capture_20k.tar.gz`, SHA256 `fe361550f8ff0440c4624562984ced18f06b3fb1bbbc0799c9ff26a513cf7ee0`. Extracted files and saved DB are under `native_evidence/`. `NATIVE_MAINTENANCE_AUDIT.json` is the first timing-free audit result. A separate reviewer then verified whole-file hashes, exact export equality with the HDF5, strict mutation/query event pairing and direct-difference FP64 truth: see `MAINTENANCE_REVIEW.md` and `MAINTENANCE_REVIEW_CHECKS.json`. All checks passed; neither audit executes the engine or interprets byte counters as copy identities. Re-run the timing-free audit with:

```bash
/Users/kexin.chu/miniconda3/bin/python /Users/kexin.chu/Github/paper-manager/Ongoing-Idea/hbf-three-residuals-2026-11-23/audit_native_maintenance.py
```

The remote CPU capture script is retained locally as `capture_native_astervec.py`; it creates a fresh output directory exclusively, so rerunning cannot silently overwrite this run. Running a fresh capture requires the same prepared `.fbin` files, wheel/environment and a new isolated output directory.

## 2. What the native trace establishes, and what it cannot establish

It establishes that a native graph/LSM vector engine can accept and serve these actual mutations on real inputs with high observed recall, and that the audit can join acknowledged logical changes to subsequent query states. The engine counters show replacement-associated tombstone/insertion activity. They do **not** enumerate rewritten graph edges or identify copied live records.

Between initial and flushed snapshots, `/proc/self/io` increased by `391231 wchar`, `385024 write_bytes`, and `4096 cancelled_write_bytes`; `read_bytes` increased by zero. These are process/kernel counters, include logging and background work, and are **not** per-mutation writes, cold physical reads, flash senses, or NAND amplification. A zero kernel read increment here is compatible with a cached small run; it is not evidence that larger indexes have no storage demand.

To prove E/F duplicate movement, an additional trace must join **the same logical record/version and content hash** across an index-maintenance copy and a separate allocation/cleaning copy, preserving source/destination offsets, trigger, begin/end and retirement. Current file sizes and aggregate counters cannot recover those identities. Host file write instrumentation could establish repeated host-layer movement; it still cannot establish hidden NAND FTL GC. No uncalibrated physical mapper is added to fill this gap.

## 3. Native baseline reproducibility: a concrete source failure and a working fallback

The public [LSM-Vec benchmark](https://github.com/NTU-Siqiang-Group/lsm-vec-benchmark) was cloned at `2dfddb827311b8a2bd40351feec438c1aa55e945`. Its LSM-Vec submodule points to `qyz-thu/LSM-Vec-with-SA-HNSW` commit `5ebedb9f6e29e892062ad9a99a657b1da4f313c3`. Native Git fetch failed twice with `Repository not found`. Therefore its published `bench_streaming` path is **not currently reproduced** by this checkout. The missing pinned engine cannot be replaced silently by a newer engine while claiming the paper reproduction.

A working native fallback was the same group's public [AsterVec](https://github.com/NTU-Siqiang-Group/AsterVec), whose current source was separately retained at `3d22cedfa5c9fc18a2a1e2d2140393d4b9b6da8f`. The executed wheel is identified by version and binary hash; that current source commit is **not asserted to be its exact build source**. Official [API documentation](https://github.com/NTU-Siqiang-Group/AsterVec/blob/main/docs/API_REFERENCE.md) describes native inserts, updates, deletes and SQ8 storage. The observed wheel's own pybind API was inspected before use. This is a native successor-engine feasibility control, not proof it is the strongest tuned maintenance implementation.

[OdinANN's native artifact](https://github.com/MachineLearningSystem/26FAST-PipeANN) was also cloned at `06ee17acaabc3be3b5af83558a1440f35c2a3006`; cloudsys02 has CMake, g++, libaio, jemalloc, tcmalloc, OpenBLAS and `strace`. Its source exposes `DynamicSSDIndex` insert/delete/final-merge operations. Its `fig12.sh` uses hard-coded datasets/index paths and cleanup commands, so it was **read only**, not executed against existing data. A small isolated build/capture remains feasible but unperformed. Its native storage boundary is a logical SSD interface; observed host writes would still not reveal physical GC.

The [LSM-Vec workload generator](https://github.com/NTU-Siqiang-Group/lsm-vec-benchmark/blob/main/driver/gen_workload.py) provides shared constructed epoch schedules and current-live-set ground truth. Its RNG-generated deletions and disjoint insertion pool are valid controlled actions, not production chronology. Default per-epoch aggregate output lacks the copy-identity events needed here. Native baseline branches must be compared independently at matched recall, active-set semantics, memory/reserve and completed maintenance; the present one-engine capture is not a comparative result.

## 4. Input provenance and existing-artifact audit

The source `../hnsw-layout-generalization/data/sift-128-euclidean.hdf5` was opened locally: train `(1000000,128)` FP32, test `(10000,128)` FP32, reference neighbors/distances `(10000,100)`. SHA256 is `dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984`. `prepare_maintenance_inputs.py` exported first 150k train rows and first 256 queries unchanged, with exclusive output creation. `maintenance_inputs/manifest.json` records hashes and the proposed 100k+50k split; the actual capture deliberately used only 20k+96 rows. Full-1M ground truth was not reused for subsets.

Existing files were searched by trace/update/maintenance/hotspot/manifest names and implementation terms, then relevant sources and schemas were read. This was a bounded local audit, not a claim about every remote artifact.

| Existing artifact | What it actually contains | Why it cannot establish this residual |
|---|---|---|
| `../hnsw-prefetch/TRACE_SCHEMA.md`, `../hnsw-cheap-prefetch/*_causal.json.gz` | Genuine SIFT/HNSW per-query causal queue/frontier records on a frozen index | No mutation chronology, copy identities or placement versions |
| `../hnsw-prefetch-load-results/source/multiquery/arrivals.py` | Seeded Poisson/constant arrivals and shuffled query cycles | Valid constructed load, not observed hot-set lifetime; no maintenance execution |
| `../hbf-dynamic-cagra-2026-11-19/` | Native CAGRA evolving query frontiers, **fixed** 10M index; scheduled gaps in `driver.cu` | “Dynamic” does not mean dynamic index maintenance; GPU-resident, no HBF/copy trace |
| `../GC-ANNS（Not Go）.md` | Earlier HNSW necessary-condition results and future native SSD validation plan | Does not locate an auditable complete operation/copy/reclamation stream |
| `../Update-Frequency-Aware Physical Design for Filtered ANNS.md` | 2,500-vector metadata-churn adapter experiment using deterministic RNG | Explicitly not upstream EMA/DIGRA; referenced legacy script/output paths absent here |
| `../systems-paper-screen-2026/compaction-connectivity/cache.py` | Taxi origin/destination keys in a controlled RocksDB fixture | Not vector search; synthetic `keys[::17]` updates; cannot concatenate into ANN evidence |
| `../agentic-ssd-workflow-pilot/` | Real/generated-agent BM25 query chains and page reads | Different retrieval backend; no index mutations; replay lacks real LLM arrival timing |
| `../agentic-rag-contention-2026-11-21/evidence/results/inv-native-r0/trace.jsonl` | 2,377 actual events, 48 tasks and 194 BM25 retrievals under one harness burst | Useful real execution, but no ANN updates, tenant allocations, physical copies or reclamation |

The last trace's SHA256 is `2b9d91f9097ad076e1a8b60b8cad2ba773228e385040cb9a861653907b54e091`. Its timestamp and buffer lifecycle fields are real; assigning new tenant roles or appending an unrelated mutation stream would construct a new workload, not recover missing historical events.

## 5. Route-level next discriminators and stopping boundaries

- **E/F:** Native workload feasibility is demonstrated. The next bounded step is source-level copy-identity instrumentation in an executable native branch, followed by ordinary lifetime-aware allocation/compaction controls. Need multiple completed maintenance cycles with reserve and retired-state accounting before claiming steady state. Source access for the pinned LSM-Vec baseline remains unresolved. If existing coordinated maintenance already avoids repeated movement, reject that proposed residual for the observed workload.
- **H:** Current repeated queries arise from phase-by-phase correctness checks and cannot demonstrate a naturally persistent hotspot. A declared constructed hot-query workload with native execution would be legitimate, but any result must be labeled that way. Need logical page requests, independent-copy placement, copy lifecycle and identical cache/HBF/write budgets; compare ordinary dynamic mirrors, migration and caching. Current capture has neither replica selection nor physical independence evidence.
- **G:** Serial capture deliberately avoids concurrency ambiguities and cannot establish isolation. Existing RAG bursts are useful for their own backend only. A new native multi-client test needs explicit weights/SLOs, common accepted actions, ready times, version semantics, cache/staging reserves and completed maintenance. Ordinary admission/fair queues are required controls. A constructed multi-client schedule is permissible, but it must generate actual native execution events; synthetic event splicing is not evidence.

**Disposition:** E/F advanced from a source-only proposal to a verified native operation/quality trace. Duplicate movement remains unvalidated because copying identities and the comparison are missing. H/G remain unvalidated because the relevant shared-resource/replica execution is absent. These evidence gaps do not exclude the routes and do not license inventing a physical HBF service model.
