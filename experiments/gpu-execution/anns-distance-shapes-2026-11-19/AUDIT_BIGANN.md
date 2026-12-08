# Independent BIGANN CPU audit

Audit passed at 2026-11-20T02:26:05.547410+00:00. No GPU context or load was started.

All 16 main repeat0 arrays and all 9 union arrays exactly match original CPU reference rows128:1024, including tie-breaking. All union per-batch output hashes and true original-ID union sizes match CPU reconstruction. Main/union runtime completion and expected repetition/range coverage pass. Main summary means match raw timing samples.

| Batch | Method | Mean batch wall ms | Mean per query ms |
|---:|---|---:|---:|
| 1 | batched_f16 | 0.399398 | 0.399398 |
| 1 | batched_f32 | 0.434282 | 0.434282 |
| 1 | fuseddp256 | 0.474687 | 0.474687 |
| 1 | grouped_f32 | 0.464205 | 0.464205 |
| 8 | batched_f16 | 2.525395 | 0.315674 |
| 8 | batched_f32 | 2.743111 | 0.342889 |
| 8 | fused256 | 2.394314 | 0.299289 |
| 8 | grouped_f32 | 2.834645 | 0.354331 |
| 32 | batched_f16 | 10.259578 | 0.320612 |
| 32 | batched_f32 | 10.770036 | 0.336564 |
| 32 | fused256 | 9.726373 | 0.303949 |
| 32 | grouped_f32 | 11.225982 | 0.350812 |
| 128 | batched_f16 | 42.332142 | 0.330720 |
| 128 | batched_f32 | 44.061039 | 0.344227 |
| 128 | grouped_f32 | 45.977397 | 0.359198 |
| 128 | warp | 41.643499 | 0.325340 |
| 8 | dense union FP16 | 3.919077 | 0.489885 |
| 32 | dense union FP16 | 13.286559 | 0.415205 |
| 128 | dense union FP16 | 56.025880 | 0.437702 |

All values above include host payload staging through returned top10; they exclude candidate generation, storage, and arrival queueing.

## Evidence limits

- Main archives only repeat0 answers (16 files,14336 query outputs). Repeats1/2 equality is supported by completed hash-bound script assertions and JSON, not separately saved arrays. Union archives all3 repeats (9 files,8064 query outputs), each independently compared.
- Both original graph suites replay only first confirmation batch at row128; no full896 resident performance claim. Full896 resident measurements are audited in the addendum below; INT8 remains outside this checkpoint.
- Main dedicated winner is selected on host-payload-to-result wall over first128 queries, not on resident GPU service. Main measures all12 variants only on first-batch resident graphs.
- Graph spans include layout/gather/conversion/norm where relevant, distance and selection; main separate distance/selection spans are separate replay experiments and must not be added as a decomposition of full graph. Union graph excludes GPU unique/dynamic allocation/H2D/D2H. Ordinary wall includes these costs.
- Union host_phase_wall_ms measures host issue or blocked durations; d2h includes any remaining prior GPU work wait. These fields are not isolated GPU kernel or transfer service times.
- 32MiB touch is cache perturbation, not certified eviction. Repeated fixed-input graphs can benefit from cache and graph replay.
- Main result binds benchmark and kernel hash but not grouped_blas helper hash. Preserved contemporaneous helper matches union result; main historical helper identity is not independently cryptographically certified by main result.
- Both experiments fix original candidate lists and top10 semantics, R=20000,D=128 public BIGANN. Neither includes ANN candidate generation, NVMe I/O, producer dependencies, arrival batching/queueing, or HBF hardware. Host wall is candidate-stage service, not whole ANNS endpoint throughput.

Source snapshots: main-v2/source; their SHA256 and binding limits are listed in AUDIT_BIGANN.json. Raw results and answers were read without modification.

## Full resident confirmation addendum

Passed: all48 answer arrays and all3 repetitions match original reference rows128:1024. Frozen choices match minimum median of five calibration graph samples on first B queries.

| B | Method | Mean batch GPU ms | Mean per-query GPU us |
|---:|---|---:|---:|
| 1 | batched_f16 | 0.052469 | 52.469332 |
| 1 | batched_f32 | 0.062990 | 62.990094 |
| 1 | grouped_f32 | 0.094598 | 94.597717 |
| 1 | warpdp | 0.032694 | 32.694476 |
| 8 | batched_f16 | 0.222059 | 27.757333 |
| 8 | batched_f32 | 0.332236 | 41.529523 |
| 8 | fuseddp256 | 0.090731 | 11.341333 |
| 8 | grouped_f32 | 0.464094 | 58.011809 |
| 32 | batched_f16 | 0.793344 | 24.792000 |
| 32 | batched_f32 | 1.235322 | 38.603809 |
| 32 | fuseddp256 | 0.244955 | 7.654857 |
| 32 | grouped_f32 | 1.715200 | 53.600000 |
| 128 | batched_f16 | 3.095503 | 24.183619 |
| 128 | batched_f32 | 4.862781 | 37.990476 |
| 128 | fuseddp256 | 0.815153 | 6.368381 |
| 128 | grouped_f32 | 6.741236 | 52.665905 |

- Resident selection uses the first B queries at row0 (B=1/8/32/128), five repeated graph samples per dedicated variant and minimum median. These are within first128; it does not tune on all128 at B<128. All896 confirmation queries are disjoint.
- All48 answer files (43008 query outputs) match original exact keys; each variant/B has 3 complete896-query repetitions. Per-batch timing index maps to row128 + index*B by hash-bound source loop; results rows do not explicitly store per-batch query IDs.
- Graph includes layout/conversion, distance and complete top10 selection. H2D, D2H, host copying, graph construction and fixed-shape metadata are outside. Timed graph event nodes are inside graph; this is GPU service span, not profiler kernel-sum or endpoint wall.
- 32MiB touch precedes every replay on same stream and outside event interval; this is a cache perturbation, not proof of cold hardware cache. No NVMe/HBF supply, candidate generation or batching-arrival latency included.
- Fixed variant order rotates by repeat; measurements are sequential and share GPU clock/thermal history. Strongest measured dedicated choice is restricted to implemented9 variants, not universal optimality.
- Resident benchmark/kernel SHA match saved source; grouped helper is contemporaneous snapshot and not hash-bound in resident result.
