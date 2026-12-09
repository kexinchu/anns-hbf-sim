# Independent native measurement review

2026-11-18, reviewer timeline_audit. This reviewer did not implement the search/I/O harness and did not execute another GPU workload. Source/protocol review and independent artifact arithmetic run on the kexin-server CPU are distinguished below.

## Contract review

The implementation closes a genuine CPU-routed, GPU-native candidate/consumer, dual-NVMe serving path. It does not splice GPU timing into a modeled I/O interval: live MIQ routing, native ADC/topR, candidate export, actual O_DIRECT reads, record gather, H2D, integer-L2/top10 and complete-result timing occur in the same query execution. CPU routing/storage control are charged; this must not be called GPU-initiated I/O.

The one GPU scheduler synchronizes each producer/consumer before reusing shared query state and scratch. In-flight requests own host descriptors, query vectors, page staging and pinned raw records. Slots are released after H2D/consumer completion. This is a legitimate bounded cross-query I/O pipeline. It is not a multi-stream GPU implementation, so if GPU/copy/dispatch becomes material that ordinary comparator remains relevant.

Open-loop arrivals are fixed before service. Scheduler delays remain in admission time. Window-completed QPS and the latency of the fully drained arrival cohort are separated. Closed-loop requests arrive when a slot becomes available, so their p99 excludes an external backlog and is not an open-loop SLO result. All reported p99s are complete-request quantiles, not sums of stage quantiles.

`pread` duration is syscall wall time containing kernel/device queueing. Native queue start minus enqueue also includes bounded-submission backpressure. The correct initial attribution label is **storage path**, not measured NAND latency or SSD-controller bandwidth saturation. Producer CUDA-event intervals include host preparation/dispatch gaps and cannot be summed into a true GPU busy fraction. Host envelopes and CUDA durations are explicitly separate.

Trace serialization and Python event-object expansion have moved after the drain. Remaining native timestamps, bounded event copying and instrumentation must still be checked in the paired trace-on/off comparison. CPU reference checks are correctly isolated to correctness runs; their numeric timing output must never enter the performance comparison. Full slot first-touch happens at startup.

Invalid runs retain incomplete state and completed rows rather than silently contributing successful survivors. More detailed persisted arrival/failed/in-flight identities would improve failure auditability, but failure-free completed runs are not invalidated by that omission. Completion does not itself imply quality qualification.

## Completed 6B runtime screen: independent audit

`screen6_v1.exit` is zero and the log ends `SUITE COMPLETE 9`. I ran `audit_complete_runs.py --prefix screen6_v1` remotely, reading only completed JSON and GT. The resulting certificate is [screen6_v1_independent_audit.json](screen6_v1_independent_audit.json).

All nine cases passed:

- Planned case count, each64-query terminal count and unique request IDs.
- Strictly ordered lifecycle timestamps, valid unique10 output IDs and sorted integer distance/ID keys.
- Independent GT hit recomputation equals every saved hit count and aggregate recall.
- Same-codec candidate-position hashes, page-key hashes, final IDs and distances are identical across all nine runtime configurations.
- Sum of per-query actual read bytes equals aggregate bytes; measurement-window completions and QPS arithmetic match.
- Per-case cache and worker-buffer ledger matches actual configuration, and performance uses verify0.

This is artifact recomputation, not an independent rerun of GPU search or proof of fresh-test independence. The result/source manifests preserve hashes; the audit separately hashes each consumed results/manifest file. It does not claim to have reread the entire1B input corpus.

|Finite development screen|Measured QPS|Complete-request p99, ms|Mean storage-path interval, ms|
|---|---:|---:|---:|
|active1, workers16, gap0|7.963|517.074|111.472|
|active4, workers4, gap0|5.004|2981.533|777.471|
|active4, workers16, gap0|10.037|1505.445|381.698|
|active8, workers16, gap0|10.119|3019.224|750.640|
|active8, workers32, gap0|11.944|2536.181|633.297|
|active4, workers16, gap2|16.656|982.289|221.812|
|active4, workers16, gap8|18.997|743.217|191.730|
|active8, workers32, gap2|18.033|1956.447|411.667|
|active8, workers32, gap0, cache256MiB|12.001|2385.875|630.825|

Every configuration returns the same empirical recall .9515625 and fraction(recall≥.9) .90625 on these64 development queries. That narrow pass is not population qualification. Runtime screening is one fixed order with two warmup requests; repeated leading configs and a larger actual-output quality cohort are still required.

The completed screen supports a stronger inference than GPU-utilization speculation: changing actual I/O worker count and extent grouping changes throughput substantially while preserving requests and answers. It points to storage-path request granularity/parallelism as material in this implementation. It does not distinguish physical flash limits from remaining host/kernel submission costs, and deeper concurrency does not automatically improve p99. Large per-query I/O residence times under concurrency must not be interpreted as exclusive device work or summed across queries.

## Remaining evidence gates before a final bottleneck statement

1. Repeat the leading gap8 configuration and a meaningful runner-up with order reversal; retain both if the ranking is unstable. Do not promote a64-query screen maximum to sustained capacity.
2. Validate each codec's actual current output at the frozen quality gate on the declared subsequent cohort. Live MIQ order differs from old routes. An8B/R20k result may trade a slower producer for fewer actual raw reads; it must be measured end-to-end, not assembled from old phase medians.
3. Complete paired trace-on/off checks and retain full-demand/extent evidence. Attribute native submission queue, pread syscall elapsed and copy/cache separately. Cross-query I/O/compute overlap should be visible in the actual host timeline.
4. Open-loop offered-load points must include queueing, backlog, all arrival-cohort results and drain. State duration, repetitions, cache warmup and SLO; short points identify a knee but do not prove infinite-horizon stability.
5. State the strongest-tested scope. Native persistent kernels, coalescing, I/O concurrency, pipeline and bounded cache are real compatible controls. Unimplemented native descriptor mapping, in-flight dedup and multi-stream GPU execution matter only if their measured costs/reuse are material, but no finite screen proves every ANNS algorithm exhausted.

Current verdict: **accept the completed screen and its bounded storage-path inference; pending quality, repeats, trace perturbation and open-loop evidence for the final throughput diagnosis.** No conclusion about HBF sense/banks or controller necessity follows from measured NVMe behavior.

## Completed 8B screen and paired-order runtime refinement

The subsequent9-case `screen8_v1`,8-case `refine8_v1` and8-case `refine6_v1` are terminal. Independent remote artifact audits passed all count, quality-arithmetic, monotonicity, I/O-byte and window-throughput checks. The audit explicitly includes `refine` in same-codec query-demand/output identity checking. Certificates are [screen8](screen8_v1_independent_audit.json), [refine8](refine8_v1_independent_audit.json) and [refine6](refine6_v1_independent_audit.json).

All8B development64 executions have identical candidate/page hashes and output keys, recall .9546875; all6B executions retain their .9515625 recall. Codec comparisons are therefore quality comparisons, not execution-equivalent comparisons. Larger-cohort quality was still pending when this section was written.

|8B/R20k completed runtime control|Measured QPS|Complete-request p99, ms|
|---|---:|---:|
|screen active1/workers16/gap0|11.730|245.790|
|screen active4/workers16/gap0|13.748|778.952|
|screen active4/workers16/gap2|21.140|656.782|
|screen active4/workers16/gap8|24.900|580.346|
|refine active4/workers16/gap8/extent64, rep0|**2.137**|**15782.114**|
|same, rep1|25.971|432.184|
|refine active4/workers16/gap32/extent256, rep0/1|21.371 /22.151|516.519 /478.666|
|refine active4/workers16/gap128/extent256, rep0/1|18.805 /19.093|518.023 /527.174|
|refine active8/workers32/gap32/extent256, rep0/1|23.898 /24.341|935.893 /758.418|

The refinement reversed configuration order for its second pass. It confirms that unlimited aggressive coalescing is not a free improvement: fewer requests can trade against more bytes, and higher concurrent-query count can raise residence/p99. The result does not establish a statistically stable global ranking from two repeats.

### The slow run is part of the result

`refine8_v1_a4_w16_g8_e64_rep0` completed successfully with unchanged answers and must not be removed. Its mean full-request latency is1869.214 ms; mean storage-path interval is1859.558 ms. Producer envelope is1.168 ms and consumer envelope .841 ms. Its storage-path p99 is15770.977 ms against full-request p99 15782.114 ms. This directly places this observed stall in the actual storage path, not the GPU candidate or consumption stage.

I independently parsed `refine_v1.iostat`, excluding each device's first since-boot row. Across137 interval samples, nvme1n1's maximum read await is59.73 ms and maximum utilization98.2%; nvme0n1's maxima are7.48 ms and81.7%. These are **suite-wide telemetry observations**. The log lacks timestamps on individual samples, so it does not independently align those maxima with the exact anomalous query/run. Await includes block-layer queueing; utilization is not a proof of maximum possible NVMe bandwidth. No claim about GC, thermal throttling, controller behavior or an intrinsic device ceiling is supported.

The observed anomaly weakens any claim of reliable25-QPS/low-tail service. It strengthens the need to retain queueing and tail behavior in the open-loop experiment. Choosing only the faster repetition, calling the anomaly invalid without evidence, or using a median across these runs to hide it would not pass review.
