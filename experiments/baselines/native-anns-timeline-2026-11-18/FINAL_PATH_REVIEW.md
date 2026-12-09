# Independent review of the measured bottleneck explanation

2026-11-18, native_path_audit. Read RESULTS.md, PROTOCOL.md, INVALID_AND_OUTLIERS.md and current native_service.py/native_io.cpp. This is an interpretation/source audit, not an independent rerun of GPU experiments or recomputation of all remote artifacts. Additional open-loop facts supplied by the coordinator are explicitly identified below.

**Verdict: accept “the measured implementation is predominantly limited by its I/O request-processing/service/queueing path, not by exhausting GPU candidate or exact-scoring compute.” Do not narrow that to pure SSD bandwidth, NAND latency, or an exclusively device-side bottleneck. CPU work inside the I/O path is not excluded.**

## What supports the conclusion

The1024-query8B/R20k run reports mean response162.296 ms, with153.689 ms in the actual native I/O call envelope, versus1.005 ms in candidate-generation envelope and0.752 ms in the full consumer envelope. GPU exact+top10 events average0.0433 ms, with0.549 ms H2D. The6B/R50k run likewise spends198.743 ms of212.108 ms response in the native I/O envelope. These are intervals from the same real requests. They establish where responses wait, rather than reconstructing an end-to-end estimate from separate fixtures.

This alone would not establish a throughput bottleneck: query-local waits can overlap. The controlled I/O organization comparison adds stronger evidence. For the same64 queries, unchanged candidates/pages/final answers, four active queries and16 workers, gap0→gap2→gap8 changes reported QPS13.748→21.140→24.900 while extents289,467→154,325→72,741 and actual read bytes2.628→3.378→4.992 GB. More bytes accompany higher throughput because request organization changes. GPU arithmetic is held fixed. That is direct evidence that this deployment's request granularity/organization materially limits completion rate.

Low GPU telemetry (coordinator reports typically1–3%) is corroborating evidence, not the main proof: nvidia-smi utilization is sampled active time, not a roofline or occupancy measurement. The actual phase events and same-answer I/O intervention are stronger. The current single-stream native producer/consumer is not shown to be near a compute ceiling.

The four-active1024-query result's mean residence and approximately24.6QPS are consistent with a closed-loop concurrency constraint. This is a useful accounting check, not independent proof of physical storage capacity or an infinite-concurrency upper bound.

## What has not been isolated

`io_thread_start_ns→io_return_ns` contains several different costs:

1. Native page-cache lookup and construction of pending Job/Requested vectors.
2. Admission/backpressure into a bounded queue, its mutex/condition-variable operations, and worker wakeups.
3. `pread` syscall elapsed time, including kernel and device queueing.
4. Worker memcpy into per-query page buffers and optional cache insertion.
5. Waiting for every extent in the query's batch to complete.

The gap intervention reduces all of Job count, queue operations, syscall count and physical read-request count while increasing bytes. Therefore it does **not** uniquely distinguish host per-request CPU overhead, kernel block-layer overhead, NVMe request/IOPS behavior, or underlying flash service. The correct name is the storage access path, including its host processing and queues.

CPU descriptor assembly is also real work:3.934 ms/query for8B,6.198 ms for6B. It is much smaller than the observed I/O envelope and the measured consumer-ready queue is small, so there is no direct evidence that this main-scheduler descriptor stage is the current dominant limit. However, its eventual throughput ceiling and competition with native worker threads remain possible. Do not write “CPU has been ruled out.” If the I/O path becomes faster, this ordinary implementation cost can become the next limit.

The most useful fine-grained check is the already-recorded per-extent timeline: distinguish enqueue/admission→worker start, syscall begin→end, and read end→copy end. Associate device telemetry with the same clock anchors. Summing all worker syscall durations is not query latency or critical-path contribution. Conversely, a long syscall can include time in the kernel queue and does not measure NAND alone. Lack of a CPU profile means CPU/kernel contributions cannot be completely partitioned in this run.

## Open-loop evidence and variability

The coordinator reports a35QPS arrival run completing approximately24.55QPS with mean admission wait12.668 s. That is consistent with offered load exceeding this run's service rate; it supports locating an actual queue before service. It does not make24.55QPS the stable capacity.

A second35QPS seed reportedly completes only6.85QPS in-window, with p99 response144.95 s and mean admission wait106.83 s. The detailed timeline/device audit of that run was still pending when this review was written. Retain it as valid unless a concrete protocol/hardware-interference invalidation is demonstrated. Its cause cannot be assigned to GC, thermal throttling or a particular device without evidence.

The earlier reverse-order8B/gap8 run at2.137QPS and p99 15.782 s is already correctly retained. Its storage-path interval is1859.558 ms against1869.214 ms response, while GPU candidate/consumer envelopes remain near1 ms. This reinforces the broad location of waiting but exposes severe state-dependent variability. Device iostat without synchronized query timestamps cannot identify a specific failure mechanism.

Consequently, the final answer should report successful normal-run rates and the valid slow runs together. Do not average away the outliers, call them invalid simply because they are slow, or promise an unconditional25QPS deployment. A declared P99/availability target and repeated open-loop stable-window evidence would be required for a service-capacity claim. The current results can establish a measured bottleneck location without establishing that capacity.

## Meaning of “strong baseline”

The credible claim is **the strongest configuration tested in this finite, compatible native IVF pipeline**, including persistent GPU topR/scoring, actual live routing, page deduplication, native persistent I/O, gap coalescing, bounded cross-query execution, pinned transfers and a native LRU comparison. Serial is an attribution control, not the winning baseline.6B and8B use their actual candidates and raw outputs; observed quality passes concern the measured cohort and policy.

This is not the globally strongest ANNS system. Unmeasured alternatives include the fuller4B/R200k codec/runtime comparison, further layout changes, GPU descriptor generation, cross-query in-flight page coalescing, other issue/queue policies, multi-stream copy/compute and GPU-initiated I/O. Their existence does not invalidate today's real timeline. It does mean no claim that all existing software has exhausted the remaining I/O cost is justified.

Comparing the1024-query6B and8B points demonstrates an observed whole-path tradeoff:8B spends more producer time but fewer raw candidates and records, and the measured normal run completes faster. Storage-state variability means one such pair is not a robust universal codec ranking. Keep it as a measured configuration comparison, with the repeated runs and slow tail attached.

## Approved wording for the user

“在这条实际运行的BIGANN-1B、GPU+双NVMe流水线中，当前限制吞吐的是I/O请求处理、存储服务及排队这条路径，GPU候选计算和精排不是当前主瓶颈。相同查询和答案下，普通合页减少请求数量，即使多读字节也显著提高了实际吞吐。尚未把I/O路径内的CPU/内核开销与SSD内部服务完全分离，所以不能进一步称为纯带宽或NAND瓶颈。实际存在严重慢运行，因此约25QPS不是稳定容量承诺。这些结果也不能直接外推HBF。”

This answers which component currently limits the tested implementation while retaining the unresolved finer-grained question. No controller modification or HBF sense/bank conclusion follows.
