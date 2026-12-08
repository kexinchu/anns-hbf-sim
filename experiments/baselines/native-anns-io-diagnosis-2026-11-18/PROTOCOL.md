# Real ANNS I/O diagnosis and compatible optimization

This experiment extends the complete native GPU + dual-NVMe BIGANN-1B path from `native-anns-timeline-2026-11-18`. Original source/results remain immutable. All compilation, test execution and numerical analysis run on kexin-server; local work is editing, artifact transfer and visual inspection. No HBF latency is simulated or substituted.

## Fixed semantics and comparisons

Use the actual full-corpus 8-byte GPU PQ index, MIQ317 routing, R20k, integer exact rerank and ordered top10. Runtime comparisons must preserve per-query candidate-position/page-key hashes and final IDs/distances. Use q0..63 only for finite configuration screening; q2000..3023 for 1024-query confirmation and reproducible open-arrival cohorts. Compare actual recall, not inherited previous quality.

All configurations use the same complete index/scratch and eight preallocated host query slots; admission is four unless explicitly varied. The runtime ceiling is 32 I/O threads, 32 active read slots, 32 MiB aligned worker buffers, and 1 GiB bounded native page cache. Different actual allocation/use below the ceiling is reported. There is no free use of unused cache allowance for unrelated state. Source snapshots include `raw_uring.hpp`, shared library and all producer/control modules.

Three ordinary backends: shared pread, per-device pread, per-device batched io_uring. At depth16, the latter two reserve8 slots per disk; shared workers dynamically serve either disk. Shared→partitioned therefore changes resource reservation and queueing, not just a lock. Partitioned pread→uring at the same per-disk depth is the cleaner API/CPU intervention. Repeat all three at depth32 before attributing any depth-related gain to io_uring. Use cache0/256/1024 MiB in combination with coalescing, and test gap/active-query controls. Configuration orders are reversed in the second pass; retain slow repeats.

Do not claim that all ANNS algorithms/layouts or all compatible implementation improvements have been exhausted. Quantify observed cache reuse and in-flight duplicate opportunities before deciding whether additional ordinary mechanisms are material. Fixed-file and fixed-buffer registration are implemented as backends3/4 with explicit resource ledgers and separate matched screens. Kernel-bypass remains untested; no exhaustion claim is made.

## Measurement boundaries

- Per-request arrival, admission, producer/export/descriptor, I/O entry/return, gather, ready-consumer wait, H2D/GPU exact and final response remain actual endpoint measurements.
- Process `getrusage` user/system time covers the complete cohort and drain before result serialization. `/proc/self/task/*/stat` before/after exposes user/system CPU for named native I/O threads and other process threads. This is CPU time, not elapsed latency, and excludes unrelated kernel tasks/interrupt CPU.
- Native detailed samples use thread CPU clocks. Caller total contains build/submit/drain; submit contains credit wait CPU. Worker read/copy/cache/batch-submit/reap fields are measured subtotals, not all dispatch costs. Copy and cache-put are separate; io_uring batch shares are accounted allocations rather than independent per-request CPU measurements.
- Eligible→admitted includes sequential submission of earlier jobs. Actual condition-variable credit wait is recorded separately at the caller. Native queue is admitted→worker start. Pread wall or async submission→completion observation includes kernel/device queues and scheduling. Neither is NAND-only time; wall minus thread CPU is not device service time.
- Detailed event retention is capped at96 sampled requests (first16, then every32nd). Its conservative maximum is explicitly in the manifest. All other requests use the original ABI without fine thread-CPU instrumentation. Profiling-off/on ABBA controls use the same actual workload. All result conversion/compression happens after the serving endpoint; any capture before gather remains charged.
- The optional privileged collector samples SMART health/thermal counters and raw block request insertion, driver issue, completion and requeue. Device-wide aggregate intervals cannot be subtracted from individual query envelopes. Issue→completion is a driver/device completion proxy, including controller queueing, not internal NAND sense time. Partial completions, requeues, missing insertion and censored outstanding work must be accounted for.

## Device diagnosis

Preserve kernel/system journal, firmware/PCIe/AER/power configuration, raw disk/process counters, temperatures and observer timing. No resets, firmware updates, raw writes, filesystem changes, sysctl changes, power-feature changes or unrelated-job termination are authorized by this protocol. User has offered sudo diagnostic access; wait for actual availability and do not request credentials in chat.

Hypotheses: host request CPU saturation; native queue/reservation blocking; kernel/device outstanding completion delays; thermal throttling; power-state transition; device errors/retries; external I/O; firmware-private maintenance. Each needs positive discriminating evidence. Absence of kernel logs, today's idle temperature, or unchanged recall does not identify the internal cause. SMART sensors/counters may be unsupported; report raw status. Reading sensors can issue admin commands and perturb power states. Record each read duration and use a no-temperature comparison if needed.

## Endpoints and stopping boundaries

Smoke/reference checks are correctness-only, never performance points. Confirm best tested configurations on 1024 queries and fixed open-arrival windows, including complete drain/no drops. An outer launcher records native abort/timeout exit codes; missing or incomplete results are invalid, not silently omitted.

If optimization removes CPU/queue overhead but completion latency or prolonged drive slowdown persists, report that residual separately. If evidence cannot distinguish firmware/thermal/power/internal retry, retain unknown cause and exact missing evidence. Never claim successful root-cause diagnosis just because the storage path is slow. Carry only semantic granularity, exposed parallelism, finite-credit and compute/I/O tradeoff observations toward HBF; do not transplant Linux/NVMe overheads or this drive's time constants into an HBF model.
