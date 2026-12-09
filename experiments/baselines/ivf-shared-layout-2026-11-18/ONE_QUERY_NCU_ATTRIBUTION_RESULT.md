# One-query complementary hardware-counter result

Authorized ordinary + NCU run completed on cloudsys02 GPU0, RTX A6000, Faiss1.14.1/CuPy14.0.1. Fixed existing T2I training row0,10M IVF4096/PQ40 IP,nprobe256,R1024,512MiB scratch. No4060 corpus or workload was transferred. Both processes exited successfully; GPU compute-process list was empty after termination and independently checked again.

The query, candidate IDs and float score bits matched exactly between ordinary and profiled executions; both actual NPZ files have SHA `c69ed5d9b229156da0d0199d1c146dcb43dec6e4f15cdeef6f38ac1a612169b9`. Three separate ordinary wall measurements after one warmup were **1141.963,962.050,911.987 us**. They are descriptive repetitions of one query, not a tail-latency distribution.

NCU captured9 kernels, below the64-launch cap, each with7 replay passes. Clock control and cache control were both `none`; no driver configuration was changed. The following durations and counters are **kernel-replay measurements**, not an additive decomposition guaranteed to equal ordinary latency.

| Kernel | Duration us | DRAM read MB | DRAM write MB | L2 traffic MB | DRAM throughput % | SM throughput % |
|---|---:|---:|---:|---:|---:|---:|
| pqCodeDistances |128.256|0.224256|9.620096|12.754240|10.532|7.143|
| pqScanNoPrecomputedMultiPass |65.440|32.214912|2.593920|35.096256|73.009|18.603|
| pass1SelectLists |497.280|2.388480|0.007680|4.213696|0.661|2.743|
| pass2SelectLists |156.736|0.318464|0.028800|0.866880|0.304|0.280|

Units are the profiler's decimal Mbyte and usecond. Percentages are the requested percent-of-peak-sustained-elapsed metrics. L2 traffic is distinct from DRAM traffic and is not inferred from index size or elapsed time. Remaining kernels include coarse GEMV/block selection and list-length prefix construction; all9 names/counters are in `one_query_ncu_compact.json`.

The scan exhibits high DRAM activity in this replay. The much longer two final-selection kernels launch only8 and1 blocks, respectively, and show low whole-device SM/DRAM utilization. That is consistent with limited available parallelism; it does not by itself distinguish instruction dependency, per-block execution cost or another local limitation. It does **not** prove the entire query is ALU-bound, globally bandwidth-bound, or optimally implemented. No counter was collected for the4060 custom6B selector, so these numbers cannot classify that implementation.

The independent same-index4060 experiment currently reports ordinary adaptive R selecting full8-subspace ADC in every LOO fold, with3.88% conditional-prefix improvement; partial4/6-subspace ADC was not selected. Its existing radix selector traverses N repeatedly and is largely R-independent. Together these observations motivate a strongest-compatible same-memory selection implementation comparison before any bottleneck-based novelty claim. They do not establish a new adaptive-depth mechanism or a new HBF controller mechanism. A confidence-based adaptive R policy is an ordinary stronger baseline, with its feature cost and training exposure charged.

Remote evidence: `/home/kec23008/ivf-shared-layout-2026-11-18/one_query_ncu_v1/`. Raw report SHA `ac23a14ebc76c68c3bb391fb6154020a5cdac0504a3740f5a840793c0ff18eaf`; CSV SHA `a639d2f4dd8acd82c0341ca61af666018d6e146bc38c22cf087fd4e5359167ed`; terminal SHA `cb9b8f788f13c8e392d677b56c9cbd7689add002795ff52a3a0fb2c3d78a5126`. Ordinary process4.40s/1.34GB peak group RSS; profiled process14.73s/1.99GB. No failure, retry or extra GPU run occurred.
