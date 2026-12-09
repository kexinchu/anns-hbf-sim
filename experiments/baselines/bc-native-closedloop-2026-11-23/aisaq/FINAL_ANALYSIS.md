# Offline final-evidence contract

Both tools are standard-library Python and live locally in this directory and on cloudsys02 under `$PROJECT/aisaq/`. They do not run ANNS or measure NVMe performance. Root owns the final selected configurations and will provide exact case paths.

```sh
python3 "$PROJECT/aisaq/analyze_stages.py" \
  --case "$PROFILE_CASE" --output "$NEW_STAGE_AUDIT_DIR" \
  --qids "$PROJECT/data/profile_qids.npy" --require-completion-guards
```

The trace must come from the instrumented profile32 case with `--trace-stages`. The tool joins query rows to original IDs, reconstructs graph blocking and PQ submission/consumption intervals, checks event order/non-overlap and reconciles graph/PQ requests, bytes and nonempty batch counts against every `bcstats` row. It writes `per_query.csv`, `intervals.csv` and `summary.json`. Native expansion iterations and hops remain distinct from actual host batches.

The graph call interval includes software submission, kernel/queueing, waiting and return processing. PQ post-submit consumption includes waiting and incremental distance computation. Output fractions are **host-call occupancy**, not pure device wait, NAND service or universal dependency DAG depth; `pure_wait_fraction` is null. Query boundaries exclude pre-worker admission/arrival queues. The trace is instrumented evidence, not primary uninstrumented QPS.

```sh
python3 "$PROJECT/aisaq/verify_fp64_results.py" \
  --base "$PROJECT/data/base.fbin" --queries "$PROJECT/data/test.fbin" \
  --ids "$COPIED_TEST_IDS" --distances "$COPIED_TEST_DISTANCES" \
  --truth "$PROJECT/data/test.truth" --output "$NEW_FP64_AUDIT_DIR"
```

Copy the final native result arrays to cloudsys02, where the original base exists. This tool checks IDs/ranges/uniqueness, recalculates every returned squared-L2 score from original FP32 components using FP64 arithmetic, validates score ordering and optionally recomputes strict common-ID recall. Defaults are exact equality (`atol=rtol=0`), validated for the integer-valued SIFT FP32 cohort. It writes per-query errors, hashes of all actual inputs, and a summary. It is a separate offline correctness audit; its memory, disk traffic and running time are not serving-cost evidence.

Both tools refuse to overwrite an existing output directory. The stage analyzer passed full and auto real32 trace reconcilations. The FP64 tool passed 320/320 exact returned distances from an existing native32 case; these self-checks validate tooling rather than select final operating points.

## Batch audit of frozen final outputs

`audit_final_outputs.py` accepts all three final matrix result directories and verifies the selection binding, dataset and binary hashes, five timing blocks per selected key, required test counters and profile cases. It audits AiSAQ, PipeANN, Starling and Octopus outputs against original FP32 vectors using FP64 squared L2. Invoke on cloudsys02, where `base.fbin` exists:

```sh
python3 "$PROJECT/aisaq/audit_final_outputs.py" \
  --selection "$FINAL/final-v1-selection.json" \
  --results "$FINAL/$TEST_MATRIX" \
  --results "$FINAL/$COUNTER_MATRIX" \
  --results "$FINAL/$PROFILE_MATRIX" \
  --data-root "$PROJECT/data" --output "$NEW_FINAL_AUDIT_DIR"
```

Preserve full matrix directory/case directory layout when copying outputs. No serving index, runtime library or executable is needed for this offline audit. `--plan-only` produces an exact file inventory; `--partial` is only for explicit partial/tool checks and must not be used to claim full final coverage. `--include-anchors` audits historical drift anchors separately: their failures are reported without invalidating selected modern baselines. Pipe asynchronous timing/counter output differences are reported and both arms checked independently; only declared page-cache on/off pairs require identical outputs.

Parser fixtures cover all four native output formats, isolated legacy anchor duplicates, legitimate Pipe timing/counter differences, and injected range/uniqueness/sorting/distance errors. Missing final coverage is rejected. These are tooling checks, not additional experiments.

## Narrow timing-byte certificate

`extract_compact_timing_bytes.py --case CASE --output NEW_DIR` accepts only the frozen v3 compact-resident float128/R64/inline0 path, checks loader metadata and native arguments, and requires successful exact-length completion guards. For that path each measured `n_ios` is one 4096-byte graph read; PQ codes are resident and cache hits do not increment the counter. Thus completed and requested host bytes both equal `n_ios * 4096`. If instrumented counters are present, every query is reconciled with graph bytes and zero PQ I/O. Full/auto/disk-PQ layouts are deliberately rejected. This says nothing about NAND senses or physical flash bytes.

The extractor passed an offline check of the already-completed `reval-b1-06cad068da753e80`: 256 queries, 56.84765625 requests/query, 232848 completed host bytes/query. This is a derivation check on an existing tuning case, not a selected final result. Evidence is saved under `evidence/compact-timing-bytes-offline-smoke-v1-summary.json`.

## Cache regeneration repeatability snapshot

At the 333-completed-row snapshot of the ongoing 444-case revalidation, 38 cached AiSAQ configurations had repeated observations. All 38 had identical ordered-list hashes and identical sorted-set hashes within the same settings. Every inspected cache export matched its recorded SHA, actual node count, unique count and valid ID range. This read-only HOME artifact audit did not read serving indices or execute ANNS. Evidence: `evidence/cache-repeatability-revalidation-snapshot-v2.json`. These observations support repeatability for the current frozen implementation and settings, while the experimental contract remains frozen policy/training input with per-process regenerated lists; they do not establish cross-version determinism. Final-tree audit remains pending.
