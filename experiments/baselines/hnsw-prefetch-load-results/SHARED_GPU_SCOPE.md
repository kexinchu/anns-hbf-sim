> Final load-study override: use shared_gpu_final_profile.json (SHA256 1a83046a03990c3e171aae272420be57b9398aa444aae00ca4a5178edfc75b1d). The original pure-distance exact timings in the table below are superseded by measured fused source gather + staging + exact costs (dispatch B1 9.900 us, B32 12.618 us). Persistent exact also uses the new fused count curve, not the older pure-distance values. Prep/score curves are retained. Raw source allocations remain referenced until exact finishes; bounded deferred-free ownership is charged in both memory ledgers. See final profile and staging/persistent raw timings.

# Shared GPU service curves

All measurement and analysis ran on cloudsys01 GPU1 (RTX A6000, GDDR6); GPU0 was not used. Full1M PQ8 codes are resident. Inputs are validation fixtures, not the527-query confirmation set. The scope is GPU primitives, not physical HBF or deployed concurrentHNSW end-to-end.

Primary case: `dispatch_microbatch_max32`. One shared nonpreemptiveGPU, choose oldest ready task kind, collect up to32 already-ready tasks of that kind without waiting to fill a batch, then complete all members after the measured full batch duration. For a size not measured, use the next larger measured size. Bank/link I/O can progress while GPU is busy; otherGPUwork queues. Record GPUbusy time, queueing delay, batch-size distribution and work bykind.

| Kind | B1 µs | B2 µs | B4 µs | B8 µs | B16 µs | B32 µs |
|---|---:|---:|---:|---:|---:|---:|
| prep | 6.166750 | 7.993000 | 8.310000 | 10.294000 | 13.519000 | 19.999499 |
| score | 6.486500 | 8.015500 | 8.072750 | 8.208750 | 8.105750 | 7.968250 |
| exact | 7.434250 | 8.069500 | 8.126500 | 8.478750 | 8.343000 | 8.519750 |

Values are means of128 complete CUDA-event timings percase, including dispatch gaps. They are not latency divided bybatch size. Warm, cache-polluted, p95, actual-frontier-count, and multistream controls are in theJSON and rawCSVs. Slight nonmonotonicity in batchduration is observed timing noise; an explicitly derived monotone-envelope sensitivity may be reported rather than silently changing raw values.

`persistent_serial_lane1` is a distinct sensitivity: use the older single-query integrated-kernel service values, but serialize everyquery prep/score/exact request through one shared FIFO lane. The old1.668µs score and dispatch-batch1 score6.487µs are different dispatch/integration implementations; their absolute difference is not a concurrency effect.

Measured multistream dispatch is not evidence for free parallel lanes. Warm score makespans B1/2/4/8/16/32 are about9.54/21.76/38.86/74.80/141.68/276.93µs; host launch submission dominates. These tests are homogeneous bykind, so they do not establish capacity for mixed prep/score/exact streams. A mixed-kernel concurrentlane model remains unmeasured. FiniteGPUcapacity must be retained.

The fixed32 workload conservatively executes32 frontiercode scores or32 exact128D distances pertask. Score accesses deterministic dispersed IDs over the real1M code array; exact reads all32 slots of a realarrival fixture, including padded zero rows when a sourcewave had fewer vectors. It is a maximum-count service fixture, not ANN-quality evidence. Actual-count validation-frontier measurements are provided as a sensitivity. Empty exact/score tasks may be skipped according to causalpolicy; positive exact counts cannot claim zero work.

Memory: the benchmark allocates256query LUTs (2MiB) and a preloaded multiwave arrivalfixture for convenience. These are not free deployment caches. With maxactive32, deployment reserves at least32×(8192B LUT+1024B ranking scratch)=294912B for thepredictor, plus common perquery search/input/exact-arrival state. A32vector rawarrival buffer is16KiB perquery, common to thecompared methods. Exact output128B and top2 IDs8B pertask fit within existing scratch bookkeeping. Codes/modelasset memory remains globallycharged.

Parity: final32tasks in actual-frontier and max32 fixtures each have zero stable-top2 target mismatches and zero exactdistance error. Query-LUT difference against independent float32 reference is at most0.0234375 because reduction order differs; it did not alter these targetchecks. This is a primitive smoke/parity check, not a fullconcurrent ANN correctness test.

Artifacts: `shared_gpu_times.csv`, `shared_gpu_max32_times.csv`, `shared_gpu_parity.json`, `shared_gpu_service_profile.json`; sources `shared_gpu_benchmark.cu`, `shared_gpu_max32_benchmark.cu`, `shared_gpu_analyze.py`, `shared_gpu_parity.py`.
