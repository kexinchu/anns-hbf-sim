# One existing A6000 query: complementary kernel attribution

Prepared for root review; no GPU launch has occurred. This does not replace the actual same-index RTX4060 partial-ADC comparison.

Use cloudsys02 GPU0, existing T2I10M IP IVF4096/PQ40 index and **row0 of existing train_queries.npz**, fixed before outcomes. Freeze source/input hashes from `profile_existing_one_query.py`, nprobe256, R1024, Faiss1.14.1, eight host threads and512MiB scratch. Both input hashes are already present in the historical extraction contract. No corpus transfer or new input is needed. Existing `profile_gpu_index.py` is unsuitable unchanged: it iterates every query over three batch sizes and four passes. The new small driver reuses its native load/search path.

Two fresh processes, sequentially:

1. Ordinary process: load once, one warmup, three same-query searches timed with wall plus final synchronization. Save exact query/IDs/score bits. These are single-query descriptive timings, not population statistics.
2. Profile process: same load and warmup, one search bracketed by cudaProfilerStart/Stop. Require exact query, IDs and score-bit parity against the ordinary artifact. Add its SHA to a child freeze. No instrumented application time is reported as ordinary latency.

Interpreter: `/home/kec23008/miniconda3/envs/gpu-anns/bin/python`. Profiler: `/usr/local/bin/ncu` (2024.1.1 observed by root). Suggested invocation flags, pending metric-name validation before execution:

```
--profile-from-start off --replay-mode kernel --devices 0
--target-processes application-only --clock-control none --cache-control none
--launch-count 64
--metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed
```

Use a fresh output directory and a root-reviewed launcher with a **120-second process-group wall cap**,8GiB group RSS cap and256MiB profiler/log artifact cap per process. Check GPU compute processes before launch and after termination, preserve any failure, and do not retry with larger limits automatically. Privileged counter access may use the already authorized sudo-n path; do not alter driver settings or clocks. `--clock-control none` prevents the profiler's default clock locking. A launch-count cap protects against unexpected expansion; if64 results are reached, report truncated coverage and do not sum counters as a complete query. Never use `--kill` because it would bypass output parity/completion checks.

Report counters by recorded kernel identity first. Identify Faiss scan/ADC kernels from their actual names; do not label all kernels ADC. Report selection, coarse routing and LUT kernels separately when identifiable. Hardware SM/DRAM percentage metrics are utilization indicators, not direct proof of an ALU or bandwidth limit. `lts__t_bytes.sum` is L2 traffic, not necessarily bytes delivered to SM; DRAM traffic is independently measured. Kernel replay can alter cache state and serialization even with `--cache-control none`: counters describe the declared replay, while ordinary timing comes from the separate process. If requested metrics are unsupported, stop and preserve the failure rather than silently substituting a full suite.

The sole valid inference is attribution of this real A6000/Faiss query. Do not transfer its DRAM bytes, utilization or bottleneck classification to the4060 custom6B kernel, different index, or HBF endpoint. No recall experiment, raw rerank or HBF operation is included.
