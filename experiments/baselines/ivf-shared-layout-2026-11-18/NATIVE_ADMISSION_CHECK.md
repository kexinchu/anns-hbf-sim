# Native adaptive admission checkpoint

All runs below execute on cloudsys01, official RaBitQ-SSD commit d789340e65be58806c502ddd1be6c19c9dc4805f, DEEP10M shared4096-centroid partition, raw padded128-dimensional records, single query thread, libaio O_DIRECT, alpha1.0. This is CPU+NVMe evidence, not HBF measurement. Queue depth is per query thread, unlike the HBF model's per-channel credit limit.

| nprobe | Queue depth | Mean latency us | Mean pages | Recall@10 |
|---|---:|---:|---:|---:|
|32|16, repeat1|3654.06|601.502|.958301|
|32|16, repeat2|3658.88|602.003|.958887|
|32|16, repeat3|3691.66|602.190|.958301|
|32|64|3186.35|734.155|.957422|
|32|256|3654.09|815.991|.957422|
|64|16, repeat1|4478.64|725.701|.984375|
|64|16, repeat2|4825.96|730.041|.983105|
|64|16, repeat3|4364.52|724.870|.984375|
|64|64|3941.43|870.374|.982910|
|64|256|4091.81|965.007|.982910|

The first original nprobe32 run had mean41324.1us but median3636.54us. Its original output remains in rabitq_validation.csv. Later repetitions followed fsync of the project's newly copied raw file and did not reproduce the extreme mean. This sequence does not establish the cause of the original outlier. Do not silently replace that run or call it a device limitation.

Greater concurrency can reduce latency while reading more pages, then lose when over-issued. This is a useful control requirement, not a new mechanism: tune fixed queue depth and include ordinary adaptive admission before evaluating an HBF-specific policy. QD64/256 currently each have one repetition, so no uncertainty claim follows from their ordering.

Direct prior-work control: [PipeANN, OSDI2025, sections4.2–4.3](https://www.usenix.org/system/files/osdi25-guo.pdf) already adapts pipeline width and interleaves issuing one request with one exploration step to refresh feedback. Its graph pipeline is not this IVF engine, but a compatible feedback-paced refill policy belongs in the baseline. The measured fixed-QD tradeoff does not establish a new admission mechanism.

Repeated identical configurations also change recall slightly. Source review found live-threshold refresh and completion-order-dependent pruning, and approximate bound margins; query LUT generation appears deterministic. Do not call alpha1 result-preserving merely from its parameter name.

The separate isolated-source audit exported final IDs after the timed segment and preserved the original binary hash. QD16 repetitions differed on one query only, with an exact-distance tie; both had FP64 ground-truth-distance-threshold recall .95927734. QD64 differed on seven queries: three tie substitutions and four non-tie improvements (queries243/325/777/865, each .9 to1.0). Its FP64 threshold recall was .95966797, whereas native ID recall was .957421875. Thus strict-ID recall reversed the quality ordering because duplicate/tied identities changed. Report both metrics and use the same quality definition across configurations; the audit does not certify all approximate bounds or all schedules. Evidence: native_ids_audit/comparison.json and exported per-query IDs.

Next gate: retain validation-only selection, audit quality variability, and compare representations and candidate semantics before adding these native costs to any HBF model. A sum of unrelated CPU/GPU/NVMe timings is not measured end-to-end performance.

## Published pruning control

The later validation sweep includes drain_alpha0.4/0.6/0.8 withQD16/64. Alpha0.4/QD16 reduces nprobe64 mean pages to502.172 and native mean to3130.79us in one run; this is stronger than treating alpha1 as the default optimum. Post-timing answer export confirms both quality gates for nprobe64.

The apparently fastest nprobe32/alpha0.4 point fails the per-query quality gate: FP64 threshold recall.957910 but only.897461 of queries reach.9. It is not eligible despite passing mean recall. Intermediate nprobe40 and48 both pass: threshold recall.969238/.975098 and query fractions.935547/.953125. Their test quality is not yet evaluated; validation selection must remain distinct from final confirmation. Exact answers and distances stay remote in native_ids_audit/; aggregate quality summaries contain no raw vectors.
