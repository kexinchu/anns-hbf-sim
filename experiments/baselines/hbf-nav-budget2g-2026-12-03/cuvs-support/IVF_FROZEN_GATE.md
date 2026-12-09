# Official IP48 baseline: independent test completed

All numerical work below ran remotely on cloudsys01 A6000. The frozen independent test completed on2026-12-04 after the1792MiB graph study released the exclusive window. The all-GPU foreign-context guard completed with returncode0 and foreign=null. Calibration ran alongside other activity and its wall times remain ineligible for exclusive performance comparisons.

Independent4096-query testing, three repetitions: recall0.9714111328125 in each repetition; service times247.264696927,246.885749413,244.922306832seconds. Median repetition service246.885749413seconds is actual CPU-backed service time, not HBF latency. This excludes inter-batch audit/artifact gaps and must not be called sustained whole-loop throughput. Independent candidate/GT/final-vector FP64-order and budget audits passed. See `../FINAL_IVF_RESULT.md` and `../ivfpq32m/final_ivf_result.json` for raw payload, graph comparisons, and measurement boundaries.

## Frozen configuration

- Official cuVS 26.10 IVF-PQ: 32M LAION vectors, 16,384 lists, PQ48/8 bits, IP candidate generation; final original FP32 squared-L2 ranking and unchanged GT.
- B128; nprobe4096; 32,768 candidates; official internal batch1.
- Common graph gather/distance provider, candidate chunks64; exact packed `(distance,ID)` selection in independent groups of16 query rows. Graph uses candidate chunks256; this workspace difference is explicit, not hidden.
- Ordinary frequency-trained raw-page cache48MiB, using only query rows0:4096. No test-query training or tuning.
- Routed device cap1984MiB plus64MiB reserve; sampled physical algorithm delta<=2GiB; pinned-host cap16GiB.

## Calibration evidence

`/dev/shm/hbf-nav-budget2g-kec23008-20261203/shared-ip48-cal48-002/summary.json`

All three calibration repetitions on rows4096:4608 have recall0.96953125, above the per-repeat0.965 gate. Full-B/full-R warmup GPU score/CPU score and exact top10 order gates passed. Forced cache-hit/cache-miss/UINTMAX-padding fixture passed.

- Allocator peak:2,078,283,748 bytes; remaining to1984MiB cap:2,091,036 bytes.
- Sampled physical delta:1,988,165,632 bytes; this is sampled, not a proof of every transient driver allocation.
- Pinned host:33,816,576 bytes.

Earlier failures remain preserved: internal batch8 search exceeded the cap; full-B CuPy argsort at R32768 ran out of workspace. Exact query-row grouping resolved the latter without changing search or top-k semantics. R8192 and16384 achieved0.9255859375 and0.951171875 respectively. The final32MiB cache calibration also passed;48MiB was selected from measured calibration capacity, leaving less than2MiB allocator headroom.

## Identities

| Artifact | SHA256 |
|---|---|
| Calibration summary | `d6678271bb004bb473b8d794dff35647272e7379e260cd7bb919fcec30c2f4c4` |
| Index | `319e1ac087905353fdeba23847c36877f78971fcbf04946e2620dd196b3d9148` |
| Frozen endpoint | `bad77e504c2b126cfd70f3e6117a047ceb31e5d91f0f9bf77acba8f0d2fbfbf9` |
| Original graph provider extraction | `67725136399e2a4af90c374fde6b03bf2d99261b52969cdbb1f60a85191e3edc` |
| Effective provider with exact row-grouped selector | `b3f3fc0c854a9bca78502ee4678cfacfd575f0ecab659d50e3a91e57f1c3ac87` |
| Training manifest | `b9ce37d907ed9cb7032987162656bf3c34b9f3e3de6ae277207fc6a6c99a3664` |
| Raw-page frequency ranking | `9522c58602c2328677c6825009e8f24c22a137708c1013acd34c37ee37f9e890` |

## Completed independent test and reproduction entry point

Remote prepared runner:

```sh
/usr/bin/python3 /home/kec23008/hbf-nav-budget2g-2026-12-03/cuvs-support/run_ivf_frozen_test.py --exclusive-server-window
```

The completed run followed explicit coordinator clearance: archive/model heavy tasks stopped and external GPU0 workload naturally finished. The runner checked all GPU compute contexts for60seconds before launch, then continuously checked for foreign contexts and would terminate only its own child on a conflict. An additional5-second/proc CPU-quiet check passed before launch. Same physical GPU1 as graph controls; independent rows4608:8704, three repeats; no tuning or favorable-repeat selection after test. The command above now rejects its already-existing output directory; do not rerun over frozen results.

Completed output is `shared-ip48-test48-001`, including `independent_cpu_audit_v2.json` and `deduplicated_quality.json`. The4092-query deduplicated sensitivity is0.9714809384164222 in each repetition; primary timings retain all4096queries. Formal test did not enable per-phase events, so its service total cannot be decomposed using the separate concurrent128-query Nsight profile. CPU-fed endpoint wall time is not HBF latency. CUDA event spans are not active-kernel-union time.
