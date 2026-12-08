# BIGANN: real small-query tuning, exact top10 fusion, and async supply

The finite tuned CUTLASS implementations are correct, including actual FP16 TensorOp and FP32 SIMT kernels. They do not beat the dedicated DP4A resident baseline on this frozen single-query-per-candidate-set trace. Fusing top10 helps some matrix tiles slightly and hurts others. Ordinary equal-buffer asynchronous supply produces substantial end-to-end stream gains, largely reducing the visibility of differences between the compute kernels.

All numbers below are same-GPU1 paired measurements from `main-v2`, not mixed with historical GPU0 tests. Kernel choices were frozen using rows0:128, three repetitions. Rows128:1024 were confirmed for three repetitions and all outputs retained. The cohort was used in earlier experiments; it is not pristine new scientific holdout. Batch/chunk sizes are predefined regimes; cross-B comparisons are reported, not presented as an independently held-out choice of chunk size.

## Resident compute

Times are mean milliseconds per batch over all896 confirmation queries ×3. Graph includes conversion/norms where needed, actual distance/mainloop, exact keys, local top10 and full global merge. Timed event nodes are inside the graph; the same32MiB touch occurs outside each graph. Transfers are excluded.

| B | Dedicated winner | Dedicated ms | Tuned materialized matrix ms | Tuned fused matrix ms | Fused winner's identical-mainloop unfused ms |
|---:|---|---:|---:|---:|---:|
| 1 | warp_dp + select256 | 0.032706 | 0.044692 | 0.044212 | 0.045440 |
| 8 | fuseddp256 | 0.091566 | 0.216360 | 0.238117 | 0.218892 |
| 32 | fuseddp256 | 0.245797 | 0.775851 | 0.787151 | 0.776107 |
| 128 | fuseddp256 | 0.818712 | 3.022604 | 2.940294 | 3.020751 |

This is genuine template/kernel tuning, not cuBLAS-parameter relabeling. Actual CUTLASS query tiles are SIMT4/8/16 and TensorOp16, with candidate tiles64/128/256 and different warp arrangements. Logical Mpad1/2/4/8/16 is reported separately from the physical tile. All calibration-selected matrix winners used the FP16-input/FP32-accumulator family. Static disassembly contains HMMA instructions in these actual compiled TensorOp kernels, and CUPTI captures the matching template kernel names. This is stronger path evidence than the earlier cuBLAS INT8 name, but not a hardware instruction-count/utilization measurement.

## Complete host-payload streams

Times are mean milliseconds for all896 queries, including host-to-pinned staging, H2D, compute/top10, D2H, slot waits, filling and final drain. Serial and async allocate the same three slots, maximum scratch and pinned buffers, and both replay per-slot CUDA Graphs. Primary streams perform no artificial cache flushing; incoming payload determines cache state.

| B | Dedicated serial / async ms | Materialized matrix serial / async ms | Fused matrix serial / async ms |
|---:|---:|---:|---:|
| 1 | 356.345 / 254.790 | 375.102 / 241.666 | 369.784 / 243.496 |
| 8 | 280.835 / 183.768 | 295.007 / 182.705 | 297.379 / 181.638 |
| 32 | 271.526 / 176.380 | 284.580 / 186.917 | 296.029 / 188.167 |
| 128 | 273.225 / 191.017 | 288.347 / 194.886 | 288.085 / 192.352 |

The smaller matrix-vs-DP gap after asynchronous supply does not mean their GPU costs became equal. It means those compute differences contribute less to this host-payload stream's makespan. There is no NVMe candidate producer, ANN search stage or HBF controller in this endpoint.

At B128, the shared allocation ledger is 5,084,599,808 explicit device-array bytes and 1,013,839,872 pinned slot-payload bytes. Sampled total device usage after the runs is 5,460,787,200 bytes, below the common32GiB ceiling. This is sampled/explicit accounting, not a certified instantaneous device-memory peak. Unused maximum conversion scratch remains allocated for the dedicated control too.

## Pinned-ready supply control

The additional B128 control pre-pins/copies the whole confirmation payload, identical for serial and async. Extra pinned bytes are2,365,554,688; preparation costs1,452.965ms and is explicitly outside this supplementary control. It does not replace the primary host-payload endpoint. Across three repetitions, dedicated serial is about99.51ms and async94.45ms; matrix serial114.34ms and async96.57ms. All outputs still match the same original reference.

Separate full896-query CUPTI pinned-ready timelines directly show real kernel/H2D overlap:

| Path | H2D union ms | Kernel union ms | Kernel∩H2D ms |
|---|---:|---:|---:|
| Dedicated async | 93.469 | 5.928 | 5.091 |
| Matrix async | 93.490 | 21.550 | 18.513 |

These are instrumented diagnostic intervals, not ordinary timing samples or achieved utilization. The last chunk must drain; its compute cannot overlap a nonexistent next payload. The original raw-staging profiles did not show kernel/H2D interval intersection and had substantially longer endpoints than ordinary runs. They warmed only rows0:128 before capturing128:1024, so first-range host mapping/staging state differs. These original profiles are retained. Four separately completed controls first warmed the complete same896-query range. Their serialized/asynchronous diagnostic endpoints are271.632/206.326ms for dedicated and289.253/201.867ms for matrix. They still show no kernel/H2D interval intersection. Instead, explicit host-staging markers establish75.321ms dedicated and75.828ms matrix staging/H2D overlap, plus5.021/17.763ms staging/kernel overlap; serialized controls have zero such intersections. Thus the primary host-payload async benefit is supported by measured CPU-staging/GPU-stage overlap. The pinned-ready controls separately demonstrate kernel/H2D overlap once staging is removed. These instrumented measurements remain separate from ordinary endpoints.

## Evidence and limits

`SUMMARY.json` verifies all156 ordinary answer arrays against old reference:48 resident,96 primary streams,12 pinned-ready streams, each all896×10 exact uint64 keys. It also validates all ten completed diagnostic answers, interval-record integrity, source hashes, sample counts and slot rotation. All three repetitions are archived. The source/build failure history is documented in `PROTOCOL.md`; none of the incorrect/unsupported attempts contribute accepted timing points. Initial `main-v1` stopped on an output-writer argument-name collision and is retained; `main-v2` is the complete run.

The result closes this finite compatible implementation challenge, not all possible kernels or all ANN workloads. It does not establish an intrinsic GPU lower bound, global optimality, a HBF sense/bank bottleneck, or controller novelty. It does establish that a correct small-query matrix implementation and top10 fusion do not remove the dedicated-path advantage in resident compute here, while ordinary buffering/async scheduling substantially improves the full host-payload stream.
