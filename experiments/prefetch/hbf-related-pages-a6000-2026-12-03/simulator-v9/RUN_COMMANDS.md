# Commands and provenance

Host: `kec23008@cloudsys02.engr.uconn.edu`.
Isolated directory: `/dev/shm/hbf-simulator-v9-20261204`.
`guard.py` sets `CUDA_VISIBLE_DEVICES=GPU-474505f8-4b3d-0ba7-65de-8014425baee0` (physical GPU1), refuses an occupied GPU, and checks for foreign GPU processes while its child runs.

Implementation and binaries were copied from the later `/dev/shm/hbf-eventlab-v8-20261204` work, not recreated from v6. `build_gpu.sh` and `build_hbxim.sh` preserve its build commands. The adapter links existing EventLab and HBXim libraries from `/tmp/anns-cagra-closure-20261202`; source and binary hashes are in `provenance.json`. The local simulator tree is `anns-hbf-sim`, git HEAD `ea763b702e67242556de063b8cc00e79a61968b3` plus pre-existing working-tree changes; do not reset that tree to reproduce this snapshot. Archived device sources and linked-library hashes are the more precise provenance.

Actual new baseline command (completed before main sweep):

```sh
python3 guard.py ./native 0 baseline.jsonl >baseline.log 2>&1
```

The baseline gate compared all40 query outputs with the previous v8 baseline, checked mean recall>=.95, mean native latency<2ms, max per-query two-repeat mean<5ms. `baseline_gate.json` contains the result.

Actual main commands, sequentially:

```sh
python3 guard.py ./native 4 native_all.jsonl >native_all.log 2>&1
python3 guard.py ./cosim_hbxim 80 144 0 4 2048 1024 1 20 16 primary.jsonl >primary.log 2>&1
```

CLI: q_begin, q_end(exclusive), k_begin, k_end(inclusive), global frames, GPU batch pages, overlap flag, HBF sense in microseconds, legacy unused channels argument, output. Queries88–111 are deliberately skipped by the harness. The last numeric argument16 is retained for CLI compatibility and **does not configure the HBXim topology**; see `cosim_hbxim.cpp` and `PROTOCOL.md` for the actual profile.

After the main process finished, `after_primary.sh` ran these commands in `no-overlap/`, with symlinks to the same binary/library/query/GT:

```sh
python3 guard.py ./cosim_hbxim 112 120 0 0 2048 1024 0 20 16 control0.jsonl >control0.log 2>&1
python3 guard.py ./cosim_hbxim 112 120 4 4 2048 1024 0 20 16 control4.jsonl >control4.log 2>&1
```

It then ran the independent CPU navigation audit and aggregate/event checks. `finalize_remote.sh` subsequently ran the independent exhaustive GPU ground-truth check and fingerprint collection. These two orchestration scripts contain the original process/marker dependencies and are **run records**, not generic launch scripts for a new directory.

To recompute local checks and this report from the archived completed outputs:

```sh
python3 analyze.py
python3 render_report.py
```

The raw simulator execution wall times remain in `primary.jsonl`; they are not search latency. Raw native profile records contain full wave page lists; timed repetitions exclude those trace copies. Do not compare native and simulated timing by subtracting the two to estimate HBF service: they use different scoring batch boundaries.
