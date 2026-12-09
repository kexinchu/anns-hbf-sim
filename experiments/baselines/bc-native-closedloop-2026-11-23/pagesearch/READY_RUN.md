# Ready native page-search artifacts

Status: deployed and preflight-validated on cloudsys01 after explicit user authorization. All 16 frozen index/binary/training file hashes match and both binaries resolve all dependencies. Three real NVMe 32-query diagnostic runs completed with the common 512-query warmup. Formal matched-recall tuning remains parent-scheduled; these instrumented probes do not establish a strongest-baseline performance result.

## Sources and immutable files

All remote paths below begin `/home/kec23008/bc-native-closedloop-20261123/pagesearch/` on cloudsys02:

| File/directory | Role |
|---|---|
| `bundle/bin/starling-search` | Official Starling query binary, common wrapper/statistics/profile instrumentation |
| `bundle/bin/octopus-search` | Published OctopusANN `dyn-page` query binary with identical wrapper |
| `bundle/indexes/` | One shared 819,204,096B shuffled graph; partition, PQ32, 1/10/25% navigation alternatives |
| `bundle/training/sift1m_sample_data.bin` | Native base-sample hot-node-cache training alternative; no heldout queries |
| `index-runtime.sha256`, `binary-runtime.sha256`, `training-runtime.sha256` | Frozen hashes |
| `indexes/sift1m_disk_beam_search.index` | Unchanged old-format graph for paired beam-search control; not part of the active page bundle |
| `pristine/{starling,octopus}-search` | Original query binaries used for bytewise output-equivalence tests |
| `correctness/` | Raw profile outputs, native statistics, per-page I/O timelines, logs and warmup fixture |
| `NATIVE_CORRECTNESS.json` | Independent FP64 distances, strict recall, pristine parity and trace-count checks |
| `*-measurement.patch` | Full instrumentation/build-only source diff against each pinned native revision |

The source revisions, dependency recovery, common-data provenance and timer semantics are detailed in `STATUS.md`. MKL libraries are coordinated by the AiSAQ agent as one shared runtime bundle; do not independently install libraries system-wide. All query binaries use the existing g++/glibc-compatible CPU environment. The partitioner is a build-only tool and need not be deployed.

## Verified deployment layout

- Binaries → `cloudsys01:~/bc-native-closedloop-20261123/pagesearch/bin/`.
- Active index directory → `cloudsys01:/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/pagesearch/indexes/`.
- Native training file → `cloudsys01:~/bc-native-closedloop-20261123/pagesearch/training/`.
- Adapter → `cloudsys01:~/bc-native-closedloop-20261123/pagesearch/run_case.py`.
- Shared data, `monitor_native.py`, lock and runtime are parent-owned common paths.

Preserve exact index and binary hashes. Use the parent's shared cooperative lock for staging/probes and formal cases, do not overlap copies or builds with timed runs, and keep the parent's NVMe free-space floor. The unshuffled graph need not be present simultaneously unless root budgets its additional 819MB.

## Invocation

```sh
python3 /home/kec23008/bc-native-closedloop-20261123/pagesearch/run_case.py \
 --root /home/kec23008/bc-native-closedloop-20261123 \
 --index /mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123/pagesearch/indexes \
 --output /home/kec23008/bc-native-closedloop-20261123/results/octopus-profile-fresh \
 --split profile --kind instrumented --method octopus --threads 8 --cpus 32-39 \
 --L 100 --width 16 --budget-mib 256 --nav-percent 10 --mem-L 16 \
 --cache-nodes 0 --cache-train common --use-ratio 1 --target-recall .99
```

Output directories must not already exist. `--kind timing` disables the detailed per-wave timeline; per-query wrapper timing and native counters remain. Timeline runs are limited to the 32-query profile split. Every ordinary warm run executes the same disjoint 512 warmup queries with the exact selected search configuration before the timed query batch. `--cold` only skips that explicit warmup; it is not a claim of clearing an SSD controller cache.

The adapter writes `summary.json` with independent strict recall, native tie-aware recall, native query-loop QPS, actual query-wrapper mean/p99, host requested bytes, native nonempty-I/O-batch count and external process-RSS feasibility. It retains `case.json`, `run.json`, stdout/stderr, native result IDs/distances and per-query CSVs. Detailed timelines record per-page offsets and host submit/overlap/wait boundaries; they do not expose physical NAND service time or a universal dependency DAG.

## Verified before deployment

Both native engines successfully traversed the shared graph on 32 real profile queries. Returned IDs and distances matched each engine's pristine executable exactly. Every one of 640 returned squared-L2 distances across both engines was recomputed by direct FP64 vector differences and matched exactly. Captured read offsets, native page counts, batch counts and timestamp ordering were independently checked.

At the diagnostic L100/W8/nav1%-L10/cache0 point, both had recall@10 0.99375. These are correctness observations, not tuned-performance results. Build-host HDD times are excluded from SSD/HBF conclusions. No strongest-compatible-baseline residual has been established by this branch.

## Completed NVMe deployment diagnostics

All three cases used the same actual native L100/W16, navigator L16, cache0, use_ratio1, 8 threads on CPUs32–39, with 512 common warmup queries. They emitted complete IDs/distances and per-page host I/O timelines. These are 32-query instrumented diagnostics, not tuning or performance winners.

| Native method and navigator | Peak process RSS (MiB) | Strict recall@10 | Requested bytes/query | Nonempty I/O batches/query |
|---|---:|---:|---:|---:|
| Octopus C5, 10% | 217.0703 | 0.996875 | 331008 | 13.25 |
| Starling, 10% | 218.6719 | 0.99375 | 351616 | 6.21875 |
| Octopus C5, 25% | 328.8047 | 0.996875 | 330240 | 12.84375 |

Whole-process GNU peak RSS includes loading and the warmup. Sampled process-tree peaks are retained separately. The 10% variants fit the provisional 256 MiB budget; the 25% variant fits 512 MiB at this configuration. Cache allocation and tuned search settings must be measured again rather than assuming these footprints stay fixed.

An independent source-vector FP64 recomputation verified all 960 emitted distances exactly. Actual `strace` confirms normal graph metadata open followed by the query reader's successful `O_RDONLY|O_DIRECT` open; the instrumented native asynchronous path rejects non-4096-byte requests or incomplete/error completions. The first audit parser incorrectly assumed only one graph open, and was corrected against the retained raw trace without repeating the native run. The trace is excluded from performance/resource conclusions.

Evidence is in `evidence/DEPLOYMENT.json`, `evidence/NVME_PREFLIGHT_CORRECTNESS.json`, the three `evidence/pagesearch-preflight-*` directories, and `evidence/pagesearch-openat-diagnostic/`. Remote paths mirror them under the common `results/` root. `run_preflight.py`, `verify_deployment.py`, `audit_nvme_preflight.py`, and `verify_io_open.py` preserve the procedures.
