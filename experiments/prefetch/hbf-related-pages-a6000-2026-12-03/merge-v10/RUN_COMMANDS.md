# Run record

Host: `kec23008@cloudsys02.engr.uconn.edu`; directory: `/dev/shm/hbf-merge-v10-20261204`.
GPU: physical GPU1, UUID `GPU-474505f8-4b3d-0ba7-65de-8014425baee0`.
`guard.py` sets visibility and rejects GPU contention. All timing runs were sequential.

1. Initial recursive-radix kernel benchmark and native gate; retained under `initial-radix/` after small-set regressions were observed.
2. `bash build_and_verify.sh`: builds native/backend and real-wave merge benchmark; measures all three exact implementations on development queries; selects `merge_policy.cfg`; runs fresh k0 baseline and all600 native records; validates per-wave search equivalence to v9.
3. `bash build_hbxim.sh`: final simulator adapter uses the same existing HBF/HBM model and libraries. It adds a deferred-merge event, fixes physical queue depth at the previous2048/stack, and allows software windows beyond4096. This build completed before the matrix.
4. `bash run_matrix.sh`: four development window/batch choices, then primary200 complete searches and48 endpoint controls, followed by CPU navigation validation. The resulting main command was:

```sh
python3 guard.py ./cosim_hbxim 80 144 0 4 8192 1024 1 20 16 primary.jsonl
```

5. `bash finalize.sh`: waits for the matrix, runs event/semantic audits and fingerprints model sources/libraries/data. It checks physical config equality against v9, accounting for v9's effective queue depth2048.

The last numeric CLI argument16 is legacy and unused; actual topology is explicit in `cosim_hbxim.cpp`. `MERGE_IMPL=faiss` selects deferred single-CTA merging for its declared control only. Other searches load the common frozen `merge_policy.cfg`; copy this file when reproducing. Query range88–111 is skipped by the harness, yielding40 evaluation queries.

The scripts contain the original server paths and overwrite named outputs; reproduce in a new isolated directory and preserve these raw outputs. Build flags, binaries and hashes are archived. Model source snapshots are in `model-source/`; source/library/data equality is recorded in `SAME_MODEL_AND_DATA.json` and `provenance.json`.

Local result reconstruction, from this directory:

```sh
python3 analyze.py
python3 render_report.py
```

The analysis also reads the preserved sibling `../simulator-v9` comparison artifacts. A model run's `simulator_wall_s` is host execution time, not ANNS latency.
