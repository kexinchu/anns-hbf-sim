# Native CAGRA control status

Updated after actual remote execution on 2026-12-03. This supersedes the preparation-only state in INVENTORY.md.

1. **GT extension completed** on GPU1, 17.29s. `exact_l2_ids_8704.npy` is int64[8704,10], SHA256 `81140a89d96ccb9f0355324b6fd07f0cddd352fe43960944cca89667e5a3a8ee`. New rows4608:8704 use exhaustive FP32 GPU flat top100 followed by FP64 candidate rerank. No retrieval candidates were evaluated on held-out test queries.
2. **GT tie audit completed** on remote CPU. 72/4096 new queries have a top10 boundary tie;3 retain a tie through top100. Full-corpus FP64 scans for these3 confirm771/191/143 equal-distance records at the threshold;3/3/0 records lie strictly below. Their threshold is globally valid, but the primary strict-ID GT is not claimed to be globally canonical smallest-ID top10 among ties. Primary GT IDs were not changed. `test_gt_fp64_distance10.npy` supports an additional predeclared tie-aware distance-validity report; strict-ID recall floor remains unchanged.
3. **Official PQ128, degree64 CAGRA build completed** on GPU1,172.98s, cuVS26.02.00. Released-raw resident RMM allocations3,885,934,592B; offline construction RMM peak46,100,643,840B. This proves index-only capacity, not4GiB serving including workspaces or qualified recall. Index remote: `pq128/index.bin`; metadata `results/build.json`.
4. **Independent calibration not yet launched.** Fresh preflight after GT tie audit found external GPU1 PID1606468 running `scripts/block_pq_device_acceptance.py` in `/tmp/anns-cagra-closure-20261202`. Root was notified; no foreign process was interrupted. Waiting for coordinated idle window.

Expected next command, only after fresh GPU1 no-context guard:

```bash
cd /home/kec23008/hbf-nav-residency-2026-12-03/native-control
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
 /home/kec23008/miniconda3/envs/gpu-anns/bin/python -u cagra_control.py calibrate \
 --root /home/kec23008/hbf-nav-residency-2026-12-03/native-control/pq128 \
 > cagra-calibration.log 2>&1
```

Calibration uses only4096:4608, mean recall qualification>=.965; lower95 retained. Candidate semantics are fixed: native search k=256, explicit ordering by approximate distance then ID, choose prefixR64/128/256, FP32 exact refinement. Calibration timing evaluates all three prefixes and is not final endpoint timing. Serving uses4GiB RMM limit plus observed physical algorithm peak checks; initial context is separate. No held-out test branch is implemented.

## Calibration update

The read-only watcher PID1612588 waited for external PID1606468 to exit naturally, then started calibration PID1612967 at UTC epoch1796331555.0256. It completed with exit0 at1796331568.5110. Eight supported configurations completed; four single-CTA configurations with itop>512 were unsupported. Best calibration strict-ID recall was0.9421875 (itop512,width1,multi_cta,R256), below0.965; no qualified configuration. The reported maximum sampled algorithm physical usage was3,992,977,408B, under4GiB. This is a genuine budget-feasible control but not yet recall-matched.

Parent authorized a fresh v2 grid: existing PQ128 index, multi_cta itop1024/2048,width1/4,k1024, explicit sorted prefix512/1024. B128 initially; B64 only if workspace budget requires. First v2 preflight detected foreign PID1619626 and exited before CUDA experiments. Read-only watcher `watch_calibration_v2.py` (tool session38764) waits at30s intervals and launches guarded `pq128-cal-v2-retry` after the foreign task exits. No test candidates have been evaluated. Earlier “calibration not yet launched” text above is superseded by this update.

## Successful expanded calibration

The first retry was safely interrupted (own process exit72) when foreign PID1621705 appeared; no result from it is valid. A strengthened watcher required three empty snapshots30s apart (60s stable idle). It launched PID1626215 at1796331878.3668, and calibration completed exit0 at1796331894.4684. Remote results: `pq128-cal-v2-stable/`; local metadata: `results/pq128-cal-v2-stable/`.

Official PQ128 degree64 CAGRA **passes both the4GiB serving budget and calibration recall gate**. With B128,multi_cta,itop1024,width1,searchk1024, explicit approximate-distance/ID ordering, and exact refinement of prefix512, mean strict-ID recall is0.96953125 (one-sided lower95=0.96375609). Refining1024 gives0.981640625. Selection gate is mean>=0.965, not the lower confidence bound. RMM peak4,163,021,823B; sampled physical algorithm peak4,198,498,304B; separate initial context385,679,360B. No batch reduction was needed.

For512 calibration queries, search GPU event total36.358ms; exact scoring of all1024 candidates1.737ms; selection for BOTH prefixes5.619ms. Host gather/supply659.886ms and wall831.098ms include the calibration harness and both alternatives. These are not final endpoint timings. A final path must freeze search1024→explicit ordering→prefix512→refine512, and count sorting/grouping/supply/selection separately. No held-out test candidate scoring was performed. GPU1 has been handed back to root; no further GPU task was launched by this agent.

## Stream-semantics audit: earlier timing evidence withheld

CPU source inspection found installed `Resources(stream=0)` skips `cuvsStreamSet` (`if stream:`); RAFT's default resource stream is per-thread, while CuPy's normal default is legacy stream0. Explicit resources disable automatic search synchronization, and `device_ndarray` does not expose producer-stream metadata. Therefore old v2 calibration timing and endpoint003 timing are **unverified_stream_semantics**, not valid performance evidence. Whether their observed answer differences are caused by stream consumption, native search nondeterminism, or another factor is unproven. Their recall measurements are provisional until the audit resolves semantics.

`audit_cagra_stream.py` is prepared, not run: calibration-only legacy-event, legacy-resource-sync, explicit-nonzero-stream, explicit-nonzero+resource-sync controls, three repeats, full1024 candidate/approximate scores, and same-candidate1024-versus512 exact-refinement score equality. Its gate requires all legal explicit-stream repetitions to match candidates and approximate scores exactly. If this fails, no test endpoint is unlocked automatically.

`cagra_endpoint_stream_fixed.py` is a new prepared, unrun source. One explicit nonzero CuPy stream context encloses Resources creation and the complete search→candidate ordering→copy→distance→top-k pipeline; CUDA events use that stream. Validation must match the independent legal-stream audit candidates, approximate scores and512 refinement scores, pass recall>=.965 and diagnostic gates. It no longer relies on old potentially unsynchronized calibration outputs. Original frozen endpoint and failed runs001–003 remain preserved. No independent test queries have been scored.

## Legal synchronized fallback passed calibration audit

The explicit-nonzero stream path crashed inside CAGRA search, including in an isolated fresh process; no endpoint or test was released. Root authorized the documented fallback: complete query input before dispatch, call `Resources.sync()` immediately after search, then consume outputs. The calibration audit uses a blocking input roundtrip to verify query equality and a resource completion barrier; the prepared endpoint uses explicit input-stream synchronization.

`sync-fallback-001` completed successfully. Same-candidate R1024 versus R512 FP32 refinement scores match bitwise. GPU top10 recall for all three independent calibration repetitions is0.9697265625, each above0.965. RMM peak4,156,205,056B, sampled physical algorithm peak4,196,401,152B, both below4GiB. Full1024 candidates and final10 answer IDs are unique.

Native candidate variability persists under these legal barriers: compared with rep0, rep1/2 change the prefix512 set for477/471 of512 queries, while mean set intersection is99.2409%/99.2466%; approximate distances for common IDs are exactly identical. Final top10 sets differ for4/0 queries. This justifies reporting repeat distributions instead of requiring an unrequested deterministic native search. The strict per-repeat recall gates remain unchanged.

Prepared `cagra_endpoint_sync_fallback.py` SHA256 `5797f0398ebe7a2210409359f78564b31e4ed460c019bb02a9a9341c01e494c8` passed remote syntax check and protocol-agent static review. It reports search dispatch→resource.sync wall time separately from data-ready CuPy event times, includes synchronization costs in complete endpoint time, and requires three calibration repetitions above0.965 before any fixed independent test. Endpoint validation/test has not yet run; GPU window returned to root/protocol. This is a safe synchronized baseline, not an overlap-optimal implementation.

## Independent endpoint test completed

The official sentinel contract was checked against version26.02 source and saved payloads; onlyUINT32_MAX+FLT_MAX padding is accepted, with at least512 valid distinct prefix entries. New source SHA85d70bec22cd9f7d3d84cbcc0d539a86f11878987d640a2998402f23e30cb292 passed fresh calibration then all three independent4096-query test repetitions. Strict recalls0.97104492/0.97121582/0.97124023, all>.96. Service totals1.52325/1.52296/1.52462s; RMM peak4,031,687,168B. Complete evidence, real timing scope, canonical and packed-layout page demands, and limitations are in FINAL_TEST_REPORT.md. Earlier preparation statements are superseded; failed tests and sources remain preserved. GPU ownership returned to root with no live watcher.
