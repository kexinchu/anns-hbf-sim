# A6000 IVF producer profiling and existing baselines

All builds, measurements and numerical analysis ran on cloudsys02, GPU 1 (RTX A6000). Validation-selected test results are complete.

## Frozen workload and evidence boundary

T2I 10M, 200-dimensional inner product, 4096 IVF lists, batches of 128. Separate 1024-query validation and 1024-query test sets; these historical test queries have been used in prior work, so this is not a pristine new holdout. Gate: mean recall@10 >= 0.95 and fraction of queries with recall@10 >= 0.9 >= 0.9.

Comparison budget: 2 GiB GPU serving allocations and 10 GiB host budget; construction peak reported separately. cuVS/RaBitQ RMM allocations capped at 2 GiB minus 64 MiB for non-RMM overhead. This allocator cap is not a measured full-process VRAM cap. Raw vectors remain host-resident. No physical HBF was measured.

## Original Faiss producer

Same IVF4096PQ40 index, nprobe=256, R=1024, 512 MiB scratch: ordinary search mean **21.681 ms/batch**. Candidate sets checked against the frozen previous output. Raising scratch to 1280 MiB, within the shared budget, gives **15.051 ms/batch**, with identical candidate sets; live allocation increment 1,841,299,456 bytes. This is an existing configuration improvement, not a proposed mechanism.

Nsight Systems captured one batch. Instrumentation increased the CPU range to 41.550 ms. All GPU kernel intervals have a 21.794 ms union. The following are stage-local interval unions on that instrumented run, NOT an additive decomposition of ordinary 21.681 ms:

| Stage | Interval union | Representative NCU counters |
|---|---:|---|
| PQ lookup-table build | 9.146 ms | DRAM 9.82%; SM throughput 7.86%; barrier stall 64.07% |
| PQ scan | 7.486 ms | DRAM 91.23%; SM throughput 28.47%; long-scoreboard stall 80.77% |
| Candidate selection | 6.787 ms | DRAM 2.27%; SM throughput 9.26%; long-scoreboard stall 27.83% |
| Coarse distance + selection | 0.072 ms | Small relative to fine search |

Two streams overlap. CPU stream-synchronize calls sum to 17.185 ms but overlap GPU execution: do not add them as independent synchronization overhead. GPU H2D/D2H copy durations are approximately 0.072/0.065 ms. NCU collected the first 64 of 114 kernels, not complete per-query instruction totals. Stall counters and SM throughput are not FLOP utilization or additive elapsed-time fractions.

The evidence supports a bandwidth-limited scan and synchronization-heavy LUT build. It does not support labeling the entire producer FP32-compute-bound. Selection requires further instruction/dependency diagnosis before assigning a single cause.

## Existing work implementation

[IVF-RaBitQ paper](https://arxiv.org/html/2602.23999v1) already covers GPU-native low-bit filtering, selective ex-code refinement, cluster-local fused selection and GPU-oriented layout. These are baseline mechanisms, not novelty for this project.

Author branch `cuvs_ivf_rabitq`, commit `33d1de70fba2bd86390ea5915c62917c3a85c2ff`, built for sm_86 against local cuVS/RAFT/RMM with a resource-accessor compatibility shim. Algorithm source was not modified. This branch can include post-paper improvements. Installed native cuVS baseline: 26.02.00.

The author implementation uses L2; preserve the original IP objective using x'=[x,sqrt(M²-||x||²)], q'=[q,0]. M²=0.9865187107914206 from database norms only. Numeric identity error on the recorded sample <=3.30e-8. Internal padded dimension 224 is included in index memory. This adaptation is an applicability limitation, not a native-IP performance claim.

Validation grid: RaBitQ 4/6 bits; LUT16, QUANT4, QUANT8; nprobe 64/128/256/512/1024. Direct top-10 failed the quality gate (best mean recall about 0.9367). A validation-driven extension adds ordinary top-32 + raw FP32 rerank; the rerank kernel is checked against CPU sequential FMA top-10 outside timing. Both candidate output and raw host gather/H2D are included in wall time.

Native cuVS IVF-PQ tunes nprobe, FP16/FP32 LUTs and output widths 10/32/128/1024. Widths >10 include actual host raw gather and GPU FP32 reranking. PQ40 is supplemented by PQ100. PQ128 construction failed in cuSOLVER's rotation QR; this is an implementation failure, not an accuracy or memory result. Allocation failures are retained as infeasible configurations. A coalesced warp distance kernel replaces an initially slow scalar-per-vector reranker; scalar runs are retained, not used as the final strongest baseline.

## Frozen test results

Selection SHA256: `31d996a7bef8e62875988aef8f41e6ef8d1b1a9e6e223559cd5d86603c1f9d26`. No test-driven retuning was performed after these results.

| Validation-selected method | Test wall ms / 128 queries | Mean recall@10 | Fraction recall@10 >=0.9 | Gate |
|---|---:|---:|---:|---|
| Native cuVS PQ100, nprobe128, FP16 LUT, top32 + FP32 refinement | 9.864 | 0.966797 | 0.930664 | Pass |
| Author RaBitQ 6bit, QUANT4, nprobe128, top32 + FP32 refinement | 6.757 | 0.953223 | 0.898438 | **Fail** |

RaBitQ's validation fraction was 0.915039. The test failure is small but violates the frozen rule, so its lower latency is **not a matched-quality win**. This does not establish that RaBitQ cannot satisfy the constraint; it establishes that the selected policy did not generalize sufficiently. Raising nprobe after viewing this test would be test tuning and is not done here.

PQ100's measured producer (query H2D, search, candidate D2H) is 7.965 ms/batch; raw host gather + H2D + FP32 scoring + selection/output is 1.899 ms/batch. RaBitQ's search CUDA-event duration is 5.898 ms, but this differs from the PQ producer wall-time boundary. The wrappers differ (C++ versus Python/CuPy), so do not attribute all wall-time differences to quantization algorithms.

The optimized PQ pipeline's 9.864 ms includes real CPU raw gather, unlike the older pre-gathered-payload rerank measurement. Do not claim a strict end-to-end speedup by dividing those historical numbers. Both new selected configurations use only 32 raw candidates/query. Relative to the old R=1024 setting, that is a candidate-count reduction, **not a measured HBF sense or read-latency reduction**.

## Residual after existing works

1. The old 21.7 ms producer is not the remaining baseline: scratch tuning alone reaches 15.1 ms, and the qualified native cuVS PQ100 pipeline has a 7.965 ms producer with far fewer raw candidates. Existing quantization, LUT precision, selection, and configuration improvements must be absorbed before claiming a research gain.
2. The old Faiss profile does not diagnose the new PQ100 or fused RaBitQ kernels. It establishes why calling the original producer FLOP-bound was misleading; new-kernel counters are required before claiming which execution resource now limits the strongest baseline.
3. On the qualified pipeline, producer work is about 81% of the measured host-resident pipeline; eliminating the remaining raw-gather/refinement path entirely could save at most 1.899 ms in this serial execution. This bound is neither an HBF model nor a physical HBF measurement.
4. The most concrete unresolved issue in this run is quality robustness: a fast validation-selected low-bit policy narrowly fails the per-query quality requirement on test. A possible direction is resource-aware effort selection with explicit per-query quality protection, but adaptive nprobe/rerank and RaBitQ filtering already exist. This is only a hypothesis, not an established novel mechanism. It needs a same-budget strong adaptive baseline and a fresh holdout before a research claim.
5. HBF-specific value remains unproven. With top32 instead of top1024, the external raw-vector demand is much smaller. A bank-state mechanism must first show that realistic HBF states change the optimal action and leave a measurable residual over query-only adaptation; this experiment has not shown that.

## Artifacts

Remote root: `/home/kec23008/hbf-existing-baselines-2026-11-19` on cloudsys02. Full `producer-timeline.nsys-rep`, SQLite, `producer-counters.ncu-rep`, counters CSV, logs, per-configuration query IDs and timings are retained there. Compact profile summary: [results/profile_summary.json](results/profile_summary.json).
