# Same-index filtering strength: evidence and design decision

## Scope

All numerical experiments and analysis ran on kexin-server or cloudsys. The main comparison fixes the original 1B, 6-byte PQ index, 317 ordered routes, 64 previously exposed development queries, full eight-subspace lookup tables, global maximum-N workspace, Rmax=100000 staging, and 256 MiB write-conditioning buffer. Conditioning is not proof of DRAM-cold accesses. Three uninstrumented wall repetitions and separate CUDA-event diagnostics were collected. All candidate sets were checked; independent raw-vector reranking audited recall. This is an exploratory sample, not a new independent test set.

Quality gate: mean strict recall@10 >=0.95 AND >=90% of queries have recall@10 >=0.9. There are nine arms: 4/6/8 ADC subspaces and R=20k/50k/100k. Partial ADC is approximate ranking, not a certified bound.

## Main result

| Arm | Mean recall | Fraction >=0.9 | Gate | Measured producer (us) | Modeled HBF (us) | Conditional sum (us) |
|---|---:|---:|---|---:|---:|---:|
| 4D, 100k | .928125 | .828125 | fail | 714.20 | 317.52 | 1031.72 |
| 6D, 50k | .948438 | .875000 | fail | 718.30 | 232.55 | 950.85 |
| 6D, 100k | .957813 | .906250 | pass | 717.81 | 328.65 | 1046.46 |
| 8D, 20k | .951563 | .875000 | fail | 739.47 | 140.56 | 880.03 |
| **8D, 50k** | **.965625** | **.906250** | **pass** | **741.23** | **238.49** | **979.73** |
| 8D, 100k | .965625 | .906250 | pass | 741.17 | 337.71 | 1078.88 |

All 4D arms fail. The only qualified 6D arm needs 100k raw candidates: its smaller producer cost is outweighed by HBF service. Best fixed means best among these nine measured arms, not globally optimal or strongest published system.

A predeclared leave-one-out ordinary baseline trains an N threshold and two arm choices on 63 queries, then applies to the omitted query. All 64 folds choose full 8D: low N uses R20k, high N R50k. Out-of-fold mean recall .9640625 and qualifying fraction .90625 pass the sample gate. Conditional mean cost is 941.74 us vs fixed 979.73 us, a 37.99 us / 3.88% improvement. Policy inference is not charged. This is ordinary adaptive R evidence, not evidence for adaptive ADC depth or a novel HBF mechanism. Overlapping folds and exposed development queries prevent a generalization claim.

## Cost attribution

For 8D/R50k, separate event diagnostics report setup/LUT 68.05 us, ADC 137.62 us, selection 467.78 us. Ordinary producer wall is 741.23 us. These are different measurements; their residual must not be called memory time. ADC includes code/LUT accesses and arithmetic; selection includes its own traffic, atomics, synchronization and compaction.

The current bounded-memory selector uses four radix histogram passes, then count/prefix/compact. Its O(N) score passes explain why reducing R alone hardly changes producer time. It has not been established as the fastest compatible selector. Therefore neither GPU-heavy nor selection-heavy establishes ALU saturation or an intrinsic HBF bottleneck.

4D/6D ADC timings are 113.37/116.12 us at R50k, but they use constant-specialized kernels while 8D initially used a generic kernel. A paired full-8D specialization control is required before attributing this difference to distance terms. Results are recorded separately below when complete.

HBF service is event-model output on actual candidate page/sector demand, with the frozen bank/channel/sense assumptions. No physical HBF was measured. Producer + HBF is a conditional serial prefix, omitting full deployed routing, exact rerank, queueing, policy cost and cross-query overlap. It is neither measured end-to-end latency nor a throughput prediction. Sense counts and bytes are not interchangeable with service time.

## Mechanism decision

The defensible problem statement is: at a fixed quality and memory budget, how much GPU work should be spent to reduce downstream raw-page service on the critical path? GPU arithmetic, GPU memory traffic, selection and HBF service must remain separate resources. A simple max(GPU,HBF) expression applies only to an appropriately overlapped steady-state pipeline; a dependent single query must pay its sequential stages.

Current results support budget adaptation but do not establish a new mechanism beyond existing query-adaptive search. All selected arms retain full ADC; current base HBF parameters do not show a measured GPU-to-HBF bottleneck switch. Prior parameter sweeps show model-dependent switches only.

A conditional candidate is to stop additional screening when its measured marginal critical-path cost exceeds the raw-page service it can remove, accounting for bank conflicts, overlapping reads and GPU selection traffic. This is a hypothesis, not novelty: ordinary confidence/budget adaptation and online cost-based control must be included. HBF-specific information is useful only if two queries with otherwise equivalent search features and resource budgets have different optimal actions because of actual bank-ready state, and a state-blind adaptive baseline loses on that pair.

Minimal falsification: freeze a strong same-memory selector and a trained query-adaptive quality baseline; replay the same real candidate streams under two legal bank-ready states; compare fixed, query-only adaptive, state-aware adaptive and future-informed oracle, charging sensing, decisions and rerank. If decisions do not change, gains vanish with the strong selector, or ordinary adaptive R captures the oracle headroom, stop this mechanism. Do not scale engineering before such a witness exists.

## Artifacts

- `partial_adc64_producer_summary.json`: measured GPU stage and wall results.
- `partial_adc64_cpu_compact_summary.json`: independent raw-quality audit, HBF model and LOO summaries.
- Remote `resident6/partial_adc64_v1/`: full rows and actual selected sets.
- Remote `resident6/partial_adc64_cpu_audit_v1/`: raw rerank results, modeled demand and policy folds.
- Original GPU completion SHA: `065c69e87c8e01ce8dbd8cd57b2be8b31eecd43e8814014c69da2a0e20422378`.
- CPU audit completion SHA: `a1bbaeed74ceba146ae1cfab54e028c736cd9e5ef0c329c76dc71bbf9834f449`.

## Complementary cloudsys02 hardware counters

One fixed real T2I10M query on A6000/Faiss IVF4096-PQ40, nprobe256/R1024, was run separately in ordinary and NCU processes. Ordinary wall observations: 1141.963, 962.050, 911.987 us. Actual candidate IDs and score bits matched. NCU captured nine kernels, below the 64-launch cap, with seven replay passes per kernel. GPU was empty after completion.

- ADC scan (`pqScanNoPrecomputedMultiPass`): replay duration65.440us; DRAM reads32.215MB, writes2.594MB; L2 traffic35.096MB; DRAM activity73.009%, SM throughput18.603% of the respective reported peaks.
- LUT (`pqCodeDistances`):128.256us; DRAM reads0.224MB, writes9.620MB; DRAM10.532%, SM7.143%.
- Selection pass1:497.280us, eight blocks; DRAM0.661%, SM2.743%.
- Selection pass2:156.736us, one block; DRAM0.304%, SM0.280%.

This real query demonstrates heterogeneous kernel behavior: substantial scan traffic and long selection with low device-wide utilization, consistent with limited parallelism. Utilization percentages do not prove a unique causal bottleneck. Replay durations are not ordinary latency; these A6000/Faiss counters cannot be assigned to the main 4060/custom-kernel experiment. They rule out treating all GPU service as pure arithmetic in the conceptual model, but do not supply the missing 4060 hardware-counter attribution.

## Paired specialization control: completed

On the same 64 queries, same full8D/R50k computation and memory budget, legacy vs constant-specialized full8D kernels produce identical full score hashes and candidate sets in all three counterbalanced repetitions. Mean query-median producer wall:735.2878 ->715.9339us, paired saving19.3539us. Mean query-median ADC:137.0275 ->116.7320us, saving20.2955us. Selection:466.7445 ->466.5935us, essentially unchanged. Compilation/JIT and CPU parity checks are outside timing.

Thus most of the original apparent advantage of partial ADC can be obtained by an output-preserving full8D specialization. This is a paired causal implementation control; do not replace individual arms of the original nine-arm experiment with cross-run timings or recompute its policy ranking from mixed runs. It further weakens an adaptive-depth mechanism, without disproving all possible forms of screening.

Completion SHA `ef0dfda480b445f2291dc0966138a51a8eaff9b5fa9b28052d70a81095526e21`; remote `resident6/adc8_specialization_control_v1/paired_summary.json`.

## Existing-matrix hindsight bound

A remote exact dynamic program over the 64x9 measured/model cost matrix minimizes total conditional cost with aggregate total top10 hits >=608/640 and at least58/64 queries having >=9hits. It returns863.966564us, mean recall .95 and qualifying fraction .90625, 77.772893us /8.25843% below ordinary LOO. It chooses4D20k for7queries,6D20k for31,6D50k for1,8D20k for25.

This is a future-informed finite-family oracle: it knows each query's actual ground-truth quality and costs for every arm before choosing, with no learning or decision overhead, and can redistribute the aggregate quality budget across queries. It does not preserve each query's recall and is not a deployable policy, a new-query estimate, or an end-to-end upper bound. This ceiling is not tiny, but its source cannot be attributed to HBF state or ADC depth without the full8D-only oracle control. The attempted SciPy import was unavailable; no package was installed. The equivalent small exact NumPy DP completed remotely without new raw/GPU work.

Full8D-only exact oracle control:884.711699us, recall .9578125 and fraction .90625, choosingR20k for62queries andR50k for2. It saves57.027758us /6.055577% beyond ordinary LOO. The nine-arm oracle adds only20.745135us beyond this ordinary-width oracle. This extra gap is confounded by the original unspecialized full8D kernel, whose independent paired control already saves about19us; do not subtract cross-run timings to manufacture a corrected oracle. Most remaining observed-matrix hindsight headroom is available to ordinary adaptive R. No new independent test set, strongest confidence-adaptive reproduction, or measured HBF end-to-end validation is completed here.
