# Current frozen execution entry point

Final selected aligned modes use `run_case_cacheplus_v3.py` and `bin/search_{control,metrics}_cacheplus_v3`. Preserve the root coordinator's selected case arguments and add `--cache-policy bfs|bfs-uncapped|sample|hybrid`. Earlier adapters/binaries remain for historical reproduction. Both arms contain the same optional cache policy, initialization fix and exact-completion guards. Final selected points require new v3 measurements; prior timing/counter results do not acquire stronger guarantees retroactively. No further baseline feature work is planned for this round.

See `COMPLETION_AUDIT.md`, `MEMORY_LEDGER.md`, `TRAINED_CACHE.md` and `FINAL_ANALYSIS.md`.

# AiSAQ deployment and run contract

The user subsequently explicitly authorized cloudsys01 deployment. Shared runtime and the exact executables have now been transferred and hash-verified there; compact/auto indices are hash-verified at `$NVME/aisaq/{compact,auto}/sift` and their 32-query NVMe preflights succeeded. Full-inline is also hash-verified at `$NVME/aisaq/full/sift`; after the coordinated resident-codec migration, NVMe available space is 5,449,854,976 bytes, above the 5 GiB floor. The full-inline source index remains on cloudsys02. Build sources remain under `/home/kec23008/bc-native-closedloop-20261123/aisaq` on cloudsys02. Preparation and preflight results are not the requested matched NVMe performance result.

## Files to preserve/deploy after authorization

- `bin/search_control`, `bin/search_metrics`, `bin.sha256`, `run_case.py`.
- `indexes/compact/sift_*` (819,204,096B graph plus 32MB PQ and pivots).
- `indexes/auto/sift_*` (same graph size, 32MB original PQ, 32MB rearranged PQ and 4MB mapping).
- `indexes/full/sift_disk.index`, `sift_pq_compressed.bin`, `sift_pq_pivots.bin` (4,096,004,096B graph); omit large sample-data and retained build graph from active NVMe copy.
- Shared runtime bundle `/home/kec23008/bc-native-closedloop-20261123/shared-mkl2025-runtime.tar.gz`; SHA256 `8eb2f119a99b1f51f193ed8e89b352a1c409e5b79f613e3e1f04e77717fc2a88`. A local staging copy is `/tmp/bc-shared-mkl2025-runtime.tar.gz`. Extract under common project `runtime/lib`, not the small NVMe filesystem.
- Root owns common `data/`, `monitor_native.py`, and `measurement.lock`. Input manifests and original query IDs remain common.

The graph `indexes/full/sift_mem.index` is retained on the build host, SHA256 `bbee4219493cc35be2fa5bcedf3db81fdc158ddb281663ba2049f3e9e8d9d056`. Compact/auto/full use that same graph and codebook. `repack.cpp` is a thin CLI invoking the official `create_disk_layout<float>` routine. Index build uses a cleanup-only environment-controlled graph-retention patch; all patches and build logs are retained.

## Example after root enables serialized measurement

```sh
python3 "$PROJECT/aisaq/run_case.py" \
 --root "$PROJECT" --index "$NVME/aisaq/compact/sift" \
 --output "$PROJECT/runs/aisaq-compact-tune-L100-W4-T1" \
 --split tune --kind timing --threads 1 --cpus 0 \
 --width 4 --L 100 --budget-mib 256 --method compact-resident
```

`PROJECT` is the approved project directory and `NVME` its approved NVMe index directory. The adapter invokes the common monitor and cooperative lock. It refuses to overwrite outputs. `--cold` skips query warmup only; it does not claim a device-cache reset. `BC_WARMUP_FILE` is set internally to the common cachetrain512 file for regular runs, using identical K/L/W/policy/concurrency before the timed interval.

Run `--kind instrumented` at the same configuration for actual requested-byte and native stage counters. On `--split profile`, add `--trace-stages` to obtain a timestamped stage trace. That trace run is not the primary timing measurement. Stages are query begin/end, graph batch read begin/end, PQ submit begin/return/all-completed. They describe actual blocking batches and native iterations, not NAND senses or an algorithm-independent causal DAG depth.

Each case writes `summary.json`, `run.json`, configuration/command/input/executable hashes, native outputs, native logs, monitor samples, and wrapper/query stats. Primary recall is common strict original-ID top10 overlap; native tie-aware recall is retained separately. QPS includes complete native query execution but excludes index loading, explicit cache warmup and output file export. Per-query wrapper latency excludes waiting for an OpenMP worker and must not be called online queue-inclusive latency. Monitor launch-to-exit separately includes loading and export. RSS cap is observed, not enforced.

## Completed correctness control

On cloudsys02's rotational build volume, all three native layout modes ran 32 actual profile queries at L100/W4/T1. For every mode, control and measurement result IDs/distances were identical, all 320 returned distances matched direct FP64 calculation from the true base/query vectors, and emitted stage records exactly reconciled with request counts/byte totals. Profile recall@10 was 0.99375 for all three. These small correctness runs do not tune or establish SSD/HBF performance. The old validated binaries are frozen separately as `bin/search_{control,metrics}_smoke_v1`; final drivers add the same minimal wrapper timing/export to both sides.
