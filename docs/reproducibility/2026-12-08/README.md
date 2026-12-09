# Fresh GitHub clone: reproducibility and safe cleanup

The starting point is merged GitHub main `e4da21dd22586028f4db8c204f2da564f5492e53`, cloned over HTTPS into a new directory. No original workspace data, vendor directories or build products were linked into it. EventLab and HBXim were fetched again by `bootstrap.py` at their pinned commits. Validation platform: macOS arm64, CMake-discovered Python 3.14.2 + NumPy 2.4.4 for CTest; explicit Python 3.13.12 + NumPy 2.4.3 for replay/layout; CMake 4.5.1, Apple C++ compiler. The Python environment/tool installation is reused; all project dependencies and binaries are newly fetched/built.

[Remote recovery update](REMOTE_RECOVERY.md): the user supplied the reachable host after the first audit. Frozen graph/query/layout inputs, hash-matched runtime libraries and the original gpu.cu have now been recovered; full GPU/search execution remains a separate gate.

## What can be reproduced

| Scope | Fresh clone status | Remaining requirement |
|---|---|---|
| Current CPU simulator and 113 registered contracts | Bootstrap and fresh Debug build; see validation.json for executed test result | Public pinned dependencies, Python/NumPy, CMake and C++20; default ON indexes, not the full CHECK/sanitizer CI matrix |
| Optional CPU Faiss IVF-PQ → EventLab closure | Passed in a new environment, including 21 negative checks | requirements-faiss.txt (Faiss 1.16.0, NumPy 2.4.6, packaging 26.4); synthetic data is generated |
| Frozen layout engine small correctness fixtures | 384 independent reference cases and 8 exhaustive ring queries passed | C++17 and NumPy; no 10M dataset needed |
| Archived code/report integrity | 8,909/8,909 Git candidates verified | This is identity checking, not a rerun of historical experiments |
| Addressed live-v1 ANNS trace replay | Input closure restored in this change; see validation.json for executed result | Download the 4 MB release bundle below; 320 query traces, frozen models and reference records |
| Historical prefetch B1/B8 causal audit | 158-member input closure restored; see prefetch-validation.json for executed result | Download the second release bundle; this audits saved runs, not new GPU searches |
| Full 10M layout/GT/training studies | Named frozen input files recovered; full study not rerun | Official 8 GB vector-prefix retrieval, path mapping and sufficient disk/compute; input identities and shapes checked |
| A6000 B1/B8 prefetch/full search and top8 studies | Graph/query/layout and historical library identities recovered; no full GPU rerun | CUDA/Faiss environment and historical rebuild acceptance, base-prefix retrieval and explicit path mapping; some additional traces still local-only |
| GPU execution, cache and large-scale baselines | Not directly reproducible | Dataset/index/model-specific dependencies and GPU environment; see linked workstream dependency files |
| Physical HBF/HBM timing | Not accepted | Software correctness and CPU replay do not supply physical calibration |

The file-level inventory remains [research-assets.jsonl](../../../manifests/research-assets.jsonl). `local-artifact` means not included in a Git clone, not necessarily missing on the original machine. The 36,623 local-artifact entries are **not** all required by every experiment. Selected JSON/JSONL inputs for the two replay/audit bundles now have downloadable counterparts; this does not publish their entire original archives. Their exact members, origins, sizes and SHA256 are in [the bundle manifest](../../../manifests/resident-live-v1-inputs.json).

Detailed unresolved dependencies: [core](../../curation/2026-12-08/workstreams/core/DEPENDENCIES.md), [layout](../../curation/2026-12-08/workstreams/layout/DEPENDENCIES.md), [prefetch](../../curation/2026-12-08/workstreams/prefetch/DEPENDENCIES.md), [GPU](../../curation/2026-12-08/workstreams/gpu/DEPENDENCIES.md), [baselines](../../curation/2026-12-08/workstreams/baselines/DEPENDENCIES.md). These historical inventories predate this fresh-clone test; the table here supersedes their statements about CPU and live-v1 input availability only.

## Run from a fresh clone

From the repository root, in a Python 3.13 virtual environment:

```sh
python -m pip install -r requirements-cpu.txt
python bootstrap.py
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTING=ON -DPython3_EXECUTABLE="$(which python)"
cmake --build build -j4
ctest --test-dir build --output-on-failure -j4
python scripts/curation/verify_assets.py
python scripts/curation/layout_smoke.py --out artifacts/layout-check
python scripts/curation/fetch_replay_inputs.py --out artifacts/live-inputs
python scripts/research_anns_acceptance.py \
  --protocol calibration/live-v1/protocol.json \
  --input artifacts/live-inputs/resident-b2-warmdiag/results \
  --frozen-c3 artifacts/live-inputs/resident-c3-acceptance-cycles/frozen-model.json \
  --nonpayload-model artifacts/live-inputs/resident-c2-warmdiag/frozen-model.json \
  --c4-records artifacts/live-inputs/resident-c4-acceptance/records.json \
  --out artifacts/live-rerun
python scripts/curation/check_live_replay.py --out artifacts/live-rerun
```

Use new output directories. Download verifies the complete bundle and every member before writing files, rejects unexpected paths/links/duplicates, and refuses overwrite. The replay does not need CUDA or vector data because it replays frozen addressed traces. Its reported `hardware_accepted=false` is intentional and must remain false. Historical prediction agreement is regression, not a fresh hardware measurement or independent model validation.

## Optional CPU Faiss closure

Use a separate Python environment because its historical NumPy pin differs from requirements-cpu.txt:

```sh
python -m venv artifacts/faiss-env
artifacts/faiss-env/bin/python -m pip install -r requirements-faiss.txt
artifacts/faiss-env/bin/python tests/haven_faiss_closure.py build/haven_online_probe artifacts/faiss-check
```

This generates synthetic inputs and checks candidate/result correctness, serialized index identity and negative cases. It is not a benchmark latency claim.

## Audit the saved B1/B8 prefetch runs

```sh
python scripts/curation/fetch_replay_inputs.py --bundle prefetch-causal --out artifacts/prefetch-inputs
python scripts/curation/audit_prefetch_archive.py --inputs artifacts/prefetch-inputs
```

The second bundle contains 158 unmodified JSONL members (about 176 MB compressed, 1.75 GB expanded). The adapter changes only the frozen auditor's hard-coded reference directory. Original assertions check query answers, wave hashes, recall, demand pages/rounds, causal checkpoint prerequisites, 64-page speculative budget and page/frame/credit lifecycle. It uses historical oracle scenarios where defined; it does not turn future information into online features or establish current online speedup.

## Cleanup boundary

Only old source files outside `anns-hbf-sim` qualify. Before unlinking each file, `cleanup_source_duplicates.py` requires the original SHA256 to match the source, the integrated local archive and the independent GitHub clone, and checks that the clone's bytes equal the blob committed at the supplied full commit SHA. It excludes symlinks, files tracked in the parent repository, changed files, local-only artifacts and integrated files. It writes a plan and per-deletion journal; no directory-wide deletion is used.

This removes redundant copies of already published code/evidence, even when a historical full experiment still lacks unrelated inputs. It does not imply that all experiments in those directories are executable. All unique raw data, unresolved files and 28.2 GiB local artifact archive remain. Original source paths in the inventory are historical provenance after cleanup; use `integrated_target` to locate the retained copy.

## Completed cleanup

After all 113 fresh-build CTests passed, 6,127 old source duplicates were removed (160,016,196 logical bytes, approximately 152.6 MiB). All corresponding integrated targets remain and their published Git blobs were verified before deletion. No local-only artifact or integrated file was deleted. [File-level deletion record](source-cleanup.json), [per-file journal](source-cleanup.journal.jsonl), and [summary](cleanup-summary.json) record the operation. Logical bytes are not a measurement of reclaimed disk space on APFS.

## 同级目录收尾

随后完成 [63 个同级 HBF/ANNS 目录的清理](SIBLING_CLEANUP.md)：另去重 8,103 份归档副本，10,054 份其余文件及 29 个链接保留到本地待审区。当前同级只保留 anns-hbf-sim；没有删除独有普通文件。


## 待审区复核完成

以上为前一阶段历史记录。随后对待审区完成实际重建和逐文件清理：删除 7,361 个可重建/重复条目（2,793,690,361 逻辑字节），保留正式证据和构建记录，仅剩 149 个未解决条目。[处理结果与验证范围](residual-review/README.md)，[逐文件缺口](residual-review/UNRESOLVED.md)。


## 保留证据的远程恢复

上一轮保留的原始证据、构建记录和验证日志现已打包至 GitHub Release；下载脚本逐文件校验并重建历史链接。[恢复方法与第二轮残留复核](residual-release/README.md)。

全新 GitHub clone 与 Release 下载恢复已经通过：2,743 文件、29 链接，11/11 完整性测试；后续清理 6 份缓存和 29 个待审链接，当前仍保留 114 个来源未闭合条目。[独立验证结果](residual-release/fresh-clone-result.json)，[当前逐文件缺口](residual-release/UNRESOLVED.md)。

最终本地清理：按用户要求删除剩余 114 个 Release 已备份且逐文件哈希一致的本地副本（48,325,263 逻辑字节），并移除待审目录。历史来源缺口仍保留记录；原始文件可通过 Release 下载脚本恢复。[清理记录](residual-release/local-residual-removal.json)。
