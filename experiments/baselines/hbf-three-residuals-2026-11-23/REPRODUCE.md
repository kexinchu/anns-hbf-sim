# Reproduction and evidence boundaries

All new native execution and A/D/B/C accounting run on `cloudsys02.engr.uconn.edu`, CPU only. No GPU kernel, physical HBF workload, or uncalibrated device-timing simulation was run. Input transfers were explicitly authorized in this conversation. Existing inputs and old evidence were preserved.

## A/D: real GPU-native frozen final candidates

Remote working directory: `/home/kec23008/hbf-three-residuals-20261123-accounting`.

Trace: `inputs/native_demands/`, 1,024 original `request_*_demands.npz`, `results.json`, `manifest.json`. Local identical copies are in this report directory's `inputs/native_demands/`. Original archive is `../native-anns-io-diagnosis-2026-11-18/native-anns-io-diagnosis-20261118-evidence.tar.gz`.

Payload: remote `immutable-bigann-payload/{vectors,ids,queries,qids,reference_keys}.npy`, with `manifest.json`. This is a durable copy of the matching historical O_DIRECT export originally read from `/dev/shm/kec23008-anns-distance-shapes-20261119/bigann-data/`, not another query cohort. The replay checks every file hash and every captured page/position hash. The durable copy's hashes are separately recorded in `immutable-bigann-payload.sha256`; the 2.7GB payload is preserved on the same remote server rather than duplicated locally.

```sh
cd /home/kec23008/hbf-three-residuals-20261123-accounting
g++ -O2 -std=c++17 -fPIC -shared ad_page_drain.cpp -o ad_page_drain.so
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
 /home/kec23008/miniconda3/envs/gpu-anns/bin/python ad_trace_accounting.py \
 --trace inputs/native_demands \
 --data immutable-bigann-payload \
 --library ad_page_drain.so --output ad-output-fresh
```

`--output` must not already exist. Canonical completed paired result: remote `ad-output-v2/accounting.json`, local `results/ad/accounting-v2.json`. Source and binary copies with `-v2` and `ad-source-v2.sha256` are frozen remotely. The earlier v1 full-page-only check is retained but superseded by v2; use v2 for conclusions and reproduction.

Both arms preserve candidate order, all 132-byte records, integer squared-L2 and distance/ID tie ordering. The CPU executor populates pages/sectors with captured requested bytes, filling unknown unrequested bytes with zero. This tests routing, assembly and result identity; it does not reread the whole physical corpus or prove a flash schedule. Input fixtures and Python validation arrays are outside the explicitly counted deployment workspace. Each arm charges its output, derived addresses, fragment allocation, receive staging and 64KiB control reserve against the same 192R-byte budget; common original descriptors, producer, scoring, allocator overhead and concurrent-query copies remain equally charged.

## B/C: causal HNSW request/cache accounting

The transferred archive is `hbf-three-bc-inputs-20261123.tar.gz` in the same remote directory. Its paths preserve the local input locations.

```sh
cd /home/kec23008/hbf-three-residuals-20261123-accounting
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
 /home/kec23008/miniconda3/envs/gpu-anns/bin/python \
 hbf-three-residuals-2026-11-23/bc_trace_accounting.py \
 --trace hnsw-prefetch/holdout_causal.json.gz \
 --metadata hnsw-prefetch/trace_metadata.json \
 --gorder hnsw-layout-diagnosis/objective_long_0.npy \
 --porder hnsw-layout-generalization/layouts/porder4096_strict.npy \
 --output bc-output-fresh
```

This preserves per-query cold starts, saved causal waves and answers. It does not rerun search or change page-mate scoring. Ordinary total-slot controls use all budgeted storage including staging; every speculative read is charged. OPT is explicitly future-aware and only bounds the chosen fixed stream/order. In particular, total-slot OPT with bypass is an optimistic relaxation, not an implementation with free extra scratch. No measured time or bank/sense mapping is present.

Canonical outputs include `accounting.json`, `per_query.jsonl`, and `witnesses.json`; the latter includes entire original query records, not snippets spliced across workloads. A witness outside prior top-8 predictions challenges that prediction pool only, not AiSAQ/PipeANN or all online algorithms.

## E/F/H/G: new actual native maintenance capture

See `MAINTENANCE_EVIDENCE.md`, `capture_native_astervec.py`, `maintenance_inputs/manifest.json`, `native_evidence/native_capture_20k/`, and `MAINTENANCE_REVIEW.md`. Remote root: `/home/kec23008/hbf-three-residuals-20261123-maintenance`.

The controlled schedule uses real SIFT vectors and actual AsterVec 0.2.2 native operations. `native_capture_20k.tar.gz` preserves events, options, hashes, counters and database files. `prepare_maintenance_inputs.py` freezes unchanged source rows. `audit_native_maintenance.py` and the independent review verify current-state outputs and trace joins. Native reruns require a new exclusive output directory and the recorded wheel/environment; do not run benchmark cleanup scripts against existing user data.

The trace is serial and small: it tests instrumentation, read-after-ack semantics and quality. There is no record-copy identity trace, physical GC mapping, forced reserve pressure, multi-cycle steady state, or comparative fastest-baseline result. These missing observations are not negative evidence about the proposed residuals.

## Closed performance gate

Current `../anns-hbf-sim/docs/ACCEPTANCE.md` states `performance_ready=false`. These artifacts do not reopen that gate. Logical page visits, transmitted-byte counts, real CPU data-movement correctness, native update/query events, physical NAND senses and end-to-end QPS are different evidence categories. None is substituted for another.
