# IVF first-round execution

Status: eight modeled cases completed, 80 ready-32 windows / 2,560 query evaluations; three actual CUDA/NVTX diagnostic profiles completed. Every final ID, R2048 candidate ID and FP32 distance matches the corresponding frozen 4,096-query functional result bitwise. Native resident IVF-PQ formal comparison also completed: 24 additional ready-32 windows, three repetitions in each model mode. Its earlier quality-run timing remains diagnostic only.

## Scope and quality

Real LAION10M (10,004,480 × 512 FP32), real exported cuVS PQ128, 8 GiB budget, ready32, training queries 0:512, held-out functional queries 4608:8704. Modeled service covers only 4608:4736. GPU0 A6000 is measured; HBF L3/P3 is an uncalibrated conditional range model, not physical HBF measurements. Each repetition starts cold; real GPU payload caches and modeled bank buffers persist across its four windows. Warmup uses training queries and clears payload/model state before measurement.

| Path | Frozen parameters | Tune512 recall | Functional4096 recall | Modeled128 recall |
|---|---|---:|---:|---:|
| A | probes1408, R2048 | .969336 | .973242 | .969531 |
| B | parent64, child56, R2048 | .972656 | .976538 | .980469 |
| C | initial512, step448, min1408, max2048, stable2 | .977344 | .981177 | .980469 |
| C-fixed | probes2048, R2048 | control | .987793 | .987500 |

This is a common recall floor, not identical quality. Failed finite-grid alternatives and B64 quality control remain archived. The tested C stop rule observes PQ top10 stability, which does not certify sufficiency of R2048 for final FP32 refinement. Its failed aggressive variants do not establish that adaptive probing is inherently unsuccessful.

## First modeled round

Mean milliseconds per ready32 window. GPU columns are synchronized CUDA event envelopes, including submission gaps within each stage; they are not kernel-only time. Model increment is computed per window as logical time minus measured GPU envelope. Functional H2D/D2H simulator bridges and Python simulation time are separately recorded and excluded from the logical clock.

| Path | L3 GPU | L3 model increment | P3 GPU | P3 model increment |
|---|---:|---:|---:|---:|
| A | 397.548 | .1441 | 397.950 | 1.1127 |
| B | 571.864 | .1589 | 574.809 | 1.0329 |
| C | 1094.815 | .1492 | 1100.182 | 1.2841 |
| C-fixed | 477.203 | .1539 | 479.110 | 1.1030 |

A/B/C have three repetitions, C-fixed one. Do not subtract separately measured L3/P3 total times and attribute their difference wholly to media: GPU timings differ. The maximum charged budget was 2,546,897,920 bytes, including reserved GPU pool, receiver and directory. Complete PQ codes fit within 8 GiB. This capacity point does not establish an offload requirement.

| Path | Cold delivery bytes | Warm mean delivery bytes | Cold/warm L3 increment ms | Cold/warm P3 increment ms |
|---|---:|---:|---:|---:|
| A | 1,096,883,392 | 210,358,144 | .3658 / .0702 | 1.6542 / .9322 |
| B | 1,503,331,008 | 134,217,728 | .5014 / .0448 | 1.7981 / .7778 |
| C | 1,187,219,968 | 200,480,405 | .3960 / .0669 | 2.1423 / .9980 |
| C-fixed | 1,300,545,920 | 181,621,589 | .4338 / .0606 | 1.7527 / .8865 |

B fills all 4,096 code lists during its first window; subsequent delivery is only raw rerank payload. Rep0 full-code-cache times are 559.131 ms logical L3 and 560.271 ms P3. A/C/C-fixed do not fill all code lists in these four windows. Their final cached-list counts are respectively 3667/3831/3968. Cold versus warm windows contain different queries, so these are workload-state observations, not a paired estimate of cache speedup.

## Resident native IVF-PQ control

The independently reviewed `native-runtime-v1` suite completed under isolation in59.19 seconds. PQ128/nprobe1408/R2048, native FP32 LUT/internal/coarse distances, the same dedicated FP32 raw rerank and8GiB/ready32 budget. Codes are legally resident, so only actual raw candidate ranges enter the conditional model. Training-only warmup uses the identical packed-uint64 sort/refine helper; each repetition resets bank state. The first window per mode includes a complete model trace; all windows preserve read known/submitted/completed timestamps and output arrays.

Mean per-ready32 GPU envelope is327.587 ms (L3) /325.819 ms (P3), with modeled read-completion increments .044783/.781554 ms. Peak charged memory is2,207,079,408 bytes, recall on the formal128 is .969531, and raw delivery is134,217,728 bytes per window. These separately measured GPU times must not be subtracted to infer media cost. Complete-repetition medians are provided by the root aggregation.

All768 final query outputs (24windows) and FP32 distances match `native-quality4096` bitwise. Native R2048 candidates do not all match bitwise: ordering changes and10 query-evaluation candidate-set differences occur at queries4671/4699. Every changed boundary ID has exactly the same independently reconstructed FP64 PQ distance within its query (`max_symmetric_score_spread=0`). This is native tie-selection variability, not the custom path's stronger candidate-array equivalence claim. The initial overstrong candidate assertion failure is preserved. No GPU rerun or relaxed final-output criterion was used.

## Actual kernel evidence and implementation limits

Three first-window FUNCTIONAL profiles exclude Python HBF-model execution and training warmup. Whole-capture kernel interval unions are A364.398, B517.755, C998.514 ms. B includes .046945 ms of kernels launched inside `region_feedback`; excluding that functional bridge gives517.708388 ms for the counted-compute kernel subset. They are diagnostic profiles, not substitutes for unprofiled formal timing. Profiled GPU event envelopes are A399.004/B599.405/C1078.002 ms, versus same-query cold-window L3 unprofiled means395.300/577.224/1067.187 ms. The profile uses FUNCTIONAL supply rather than running the Python model, so this difference combines instrumentation and harness conditions.

The stage NVTX range ends before the completion event synchronizes. Therefore simple temporal intersection with that NVTX range misses asynchronous tails; the original `*-analysis.json` compute-intersection fields must not be interpreted as GPU occupancy or host gaps. `profile_correlate.py` instead assigns each complete kernel duration to its runtime launch's innermost application NVTX range using correlation IDs. All kernels matched (3218/4950/8559).

| Launch-attributed kernel duration ms | A | B | C |
|---|---:|---:|---:|
| LUT | 41.162 | 53.704 | 119.385 |
| ADC | 28.944 | 69.639 | 36.210 |
| LOCAL_TOPR_MERGE | 292.683 | 388.913 | 840.883 |
| Raw refinement | 1.269 | 1.270 | 1.278 |

The main residual is this implementation's dense masked score materialization and full argsort. C scans only newly admitted query/list pairs, but each wave reconstructs dense B×union-list LUT/scores and repeats topR sorting. The adaptive control kernel itself is only .128 ms in the C capture. Main unprofiled C grouped ADC/topR envelope is 1033.854 ms versus C-fixed446.624 ms; this is not proof of unavoidable feedback cost. Specialized partial selection, masking-aware grouping and normal batching remain meaningful software baselines.

A and C already know every potential list address after coarse routing. C's feedback decides whether to admit additional demand; it does not discover otherwise unknowable addresses. B uses scatter region packages, not a newly contiguous physical layout. All raw candidate addresses for B32 are known before refinement, but this reference issues/read-refines one query at a time. Ordinary batch/asynchronous issue can improve this policy, so its residual is not evidence requiring a new controller.

Detailed first-window model event logging occurs outside GPU stage event intervals. It increases harness time and may indirectly perturb host/device conditions; repetitions and per-window results remain available. No SM utilization, DRAM counter, strongest-pipeline optimality, or OSDI novelty claim follows from this first round.

## Evidence

- `formal-main-v1/`: configs, loaded-source copies, all answers, rows, bounded full traces and completion markers.
- `runtime-final-v1/`: immutable executed source and SHA256SUMS.
- `formal-summary.json`: all/cold/warm measured and modeled components and cache progression.
- `formal-output-equivalence.json`: 80-batch equality checks against held-out functional outputs.
- `profiles-v1/`: raw nsys reports, SQLite, application-correlation analysis and profile endpoint metrics.
- `isolation-main-v1/`, `isolation-profile-v1/`: GPU process/clock monitoring and return codes; no competing GPU contexts.
- `quality4096-v1/`, `quality-B56-4096/`, `native-quality4096/`: functional quality, not full modeled service.
