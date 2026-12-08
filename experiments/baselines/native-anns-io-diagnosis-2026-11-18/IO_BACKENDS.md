# Native I/O diagnosis backends and telemetry

Implementation and CPU-only correctness tests completed on kexin-server. Existing `native-anns-timeline-2026-11-18` artifacts were not changed. New authoritative remote directory is `/home/kexin/native-anns-io-diagnosis-20261118/`.

## Interfaces and resource contract

The original `io_create`, `io_read`, `io_destroy`, and `gather_records` remain available. IoStats and IoEvent retain their original 80-byte ABI (ten uint64 fields).

```
void* io_create_ex(const char* p0, const char* p1,
                  int worker_budget, uint64_t cache_bytes,
                  int backend, int inflight);
int io_read_ex(void* ctx, const uint64_t* keys, size_t n, uint8_t* output,
               int gap_pages, int max_extent_pages,
               IoStats* stats, IoEvent* events, size_t maxevents,
               IoTelemetry* telemetry, IoDetail* details, size_t maxdetails);
```

Backend 0 is a shared pread worker queue; backend1 uses one independent queue and reserved workers per disk; backend2 uses an independent native io_uring ring per disk; backend3 adds fixed registered files and backend4 adds fixed registered files plus fixed registered buffers. Backend0 retains round-robin extent order from the previous implementation. Backend1/2/3/4 have independent admission checks: a full slow-disk queue does not prevent admitting ready extents to the other disk. The producer waits only if every queue with remaining work is full. Each disk retains per-query ascending extent order. Other query callers may interleave legally.

Final worker wakeups use a condition variable per queue and notify_one for the target queue. Backend0 therefore preserves the original shared-worker notify_one policy rather than introducing a thundering herd. Queue-space notifications remain notify_all for callers, because callers may have different remaining target disks; waking only an ineligible caller can prevent progress. The pre-fix source/library/certificates are preserved in `pre_cv_reference/` and are not the final performance implementation.

Native threads are named `ioS00`... for shared pread, `ioD0_00`... and `ioD1_00`... for per-disk pread, and `ioU0`/`ioU1` for ring threads. Parent can sample `/proc/self/task/<tid>/stat` utime/stime at complete-window boundaries to distinguish sampled user and system CPU in those threads. CLOCK_THREAD_CPUTIME_ID below is total thread CPU, **not userspace-only CPU**. Neither method captures all independent kernel io-wq, interrupt or softirq work; device/system counters remain separate evidence.

Require `1 <= inflight <= worker_budget <= 128`; backend1/2/3/4 require inflight>=2. With a 16-thread budget and16 read slots:

|Backend|Actual I/O threads|Maximum active reads|Aligned buffers|Queued jobs|
|---|---:|---:|---:|---:|
|0 shared pread|16|16 globally|16 MiB|64 globally|
|1 per-disk pread|8 per disk|8 per disk|16 MiB|32 per disk|
|2 per-disk io_uring|1 per disk|8 per disk|16 MiB|32 per disk|
|3 io_uring fixed files|1 per disk|8 per disk|16 MiB|32 per disk|
|4 io_uring fixed files and buffers|1 per disk|8 per disk|16 MiB|32 per disk|

Thus resource **limits** are matched, actual thread use differs. io_uring does not create16 depth1 rings just to match thread count. Odd limits reserve ceil(inflight/2) slots for disk0 and floor for disk1. This fixed partition may underuse capacity on skewed inputs; no optimal split or dynamic pooling is claimed. Rings may be rounded up internally by the kernel, but software never activates more than the explicit slot limit.

Cache is the same fixed-capacity shared LRU from the original implementation. `cache_bytes/4160` is the entry capacity; aligned buffers, output staging, ring mappings, caller metadata and allocator/context overhead are additional. A queue holds at most four pending jobs per configured read slot. All query metadata remains bounded by the service's own active-query/page limits. No cross-query in-flight deduplication exists. Cache is empty on each new context.

Native syscall io_uring requires only the system's `linux/io_uring.h`; no liburing, new system packages or sysctl changes were used. Backend2 issues IORING_OP_READ with ordinary **unregistered** file descriptors and reusable **unregistered** aligned buffers. Backend3 registers one file per ring and uses IOSQE_FIXED_FILE. Backend4 also registers that ring's existing 1 MiB aligned buffers and issues IORING_OP_READ_FIXED with the local slot as buf_index. None uses SQPOLL or IOPOLL. No registration failure silently falls back to another backend. It submits multiple SQEs in one enter call and collects CQEs before refilling available slots. The tiny probe submitted two actual O_DIRECT reads and verified all bytes (`uring_probe.json`).

## Struct definitions for ctypes

All fields below are uint64, each structure is128 bytes. Use this exact order:

```
IoTelemetry:
version, backend, worker_budget, actual_threads, inflight_limit, buffer_bytes,
build_wall_ns, build_cpu_ns, submit_wall_ns, submit_cpu_ns,
credit_wait_wall_ns, credit_wait_cpu_ns,
drain_wait_wall_ns, drain_wait_cpu_ns, caller_cpu_ns, details_written

IoDetail:
eligible_ns, admitted_ns, queue_depth_at_admit,
read_cpu_ns, read_syscall_wall_ns, read_syscall_calls,
copy_cpu_ns, copy_wall_ns, cache_put_cpu_ns, cache_put_wall_ns,
submit_cpu_share_ns, reap_cpu_share_ns, completion_observed_ns,
submit_batch_size, backend, buffer_slot
```

The original fields remain:

```
IoStats:
pages,hits,extents,read_bytes,start_ns,done_ns,error,
events_written,cache_entries,cache_capacity

IoEvent:
enqueue_ns,start_ns,read_begin_ns,read_end_ns,copy_end_ns,
disk,first_page,length_pages,requested_pages,worker
```

IoDetail[j] matches IoEvent[j] in **actual admission order**, when both arrays have the same sufficient capacity. Admission order can differ from input extent order when a disk queue is full. Output pages always remain in original sorted-key order. For full logging allocate >=n entries for both arrays. Cache hits have no read event/detail.

## Time and CPU meanings

Wall timestamps use CLOCK_MONOTONIC; threadCPU uses CLOCK_THREAD_CPUTIME_ID. Neither is a physical device clock. Parent can align wall timestamps with Python monotonic_ns on the same host.

- `build_*`: caller validation, cache-hit lookup/copy, miss grouping, round-robin/relevant queue index construction. Cache-hit copying belongs here, not to read events.
- `submit_*`: caller admission loop. It **includes** credit_wait, so these quantities must not be added. CPU samples during condition-variable waits capture the caller's own scheduling/system-call CPU, not the worker CPU.
- `credit_wait_*`: waiting because every remaining target queue is full. This is native queue admission backpressure; not hardware AXI or NVMe credits.
- `drain_wait_*`: after all jobs have been admitted, waiting for batch completion. Workers may already have completed many jobs during submit; drain is not the sum of read durations.
- `caller_cpu_ns`: complete calling thread cost. It does not include worker or kernel io-wq CPU.
- Every job's eligible_ns is the time all of this call's extents were built. Original enqueue_ns now equals this eligibility time. `admitted_ns-eligible_ns` includes waiting behind earlier submission work and queue admission. `start_ns-admitted_ns` is worker-queue waiting after acceptance. Do not compare the old event's queue interval without acknowledging this semantic refinement.
- `queue_depth_at_admit` is the number of native pending jobs in that queue immediately before insertion. It is not device queue depth or kernel block queue occupancy.
- For pread, read_cpu_ns and read_syscall_wall_ns bracket the actual pread calls (including retries); their difference includes blocking and scheduling, not only storage. Calls include failures/short reads.
- For io_uring, read_cpu_ns/read_syscall_wall_ns/read_syscall_calls are zero because no per-request blocking read syscall exists in the ring thread. Read-begin marks SQE preparation; completion_observed/read_end marks userspace CQE observation. That interval includes submission, kernel/driver queues, device work and delayed reaping. It is only a software-visible completion proxy.
- io_uring submit/reap CPU is shared. Each batch's measured threadCPU is divided across its submitted or collected operations; integer remainders are assigned to the first items. These are explicitly attributed shares, not individually measured per-request CPU or whole-system I/O CPU.
- Copy CPU/wall covers all requested-page memcpy operations in the extent; cache_put CPU/wall covers subsequent cache maintenance, including mutex waits in wall time. Gap pages are physically read but not copied/cached. CPU timing is per extent, not per page, to limit probe overhead.

No field claims pure NAND service. Physical block issue→completion tracing, if available, is a separate proxy with its own attribution constraints. Pread wall time cannot substitute for that evidence.

`io_read` forwards null extended telemetry. This skips detailed pread/copy/cache CPU sampling and can serve as a same-backend instrumentation-off control. Ordinary wall event timing and ring bookkeeping remain. Extended telemetry overhead must still be measured in the end-to-end service; correctness tests do not establish low perturbation.

## Correctness and failure behavior

The three backends passed12 tests each on tiny temporary files, including8 simultaneous callers, full output equality across namespaces, gap accounting, cross-page132B gather, cold/warm/evicting caches, event limits, short-read/EOF draining and a64-job single-disk request larger than the queue. The tests validate extended structs, timestamp order, slot/worker assignments and caller CPU accounting. Certificates `IO_TEST_BACKEND_{0,1,2}.json` bind test/library/source/header SHA256 and were rerun after the wakeup fix and thread naming. The pre-registration library SHA256 was `6872cc8a696739e1d3f35bdaec763b2ef8d2d5505af7ea072d1628acbc9d04c6`, source SHA256 `b167cb11dba9ba81c5d2ce38aa643ccdcde2765f22b919ca2a3ba967704e68fb`. No GPU or large corpus/storage-pressure test was run here.

O_DIRECT operation errors become failed batches and all other accepted operations drain before return. io_uring short reads also fail the batch; output must not be consumed. Setup errors return null/errno. An unrecoverable runtime io_uring_enter failure or corrupt completion is fail-closed with process abort, rather than reclaiming buffers still potentially owned by the kernel. Parent must retain the failed run and use its external watchdog; this library does not promise recovery from arbitrary ring corruption or device hangs.

Context destruction requires no active io_read callers. Context and queues must not be shared across fork. Source/certificate validity does not establish real-corpus parity, quality, throughput or the strongest possible storage implementation; parent must evaluate those in the full native service.

## Registered-resource extension (backend3/4)

`int io_get_resources(void* ctx, IoResources* out)` returns 0 on success and -1/EINVAL for null arguments. No old ABI changed. IoResources is 128 bytes, exactly 16 uint64 fields in this order:

```
version, backend, registered_files, registered_buffers, registered_buffer_bytes,
ring_mapping_bytes, ring_mapping_page_bytes, sq_entries, cq_entries,
setup_wall_ns, register_wall_ns, memlock_soft, memlock_hard, buffer_bytes,
kernel_extra_bytes, reserved
```

`registered_files` and `registered_buffers` count successful registrations. Backend3 reports two files and zero buffers; backend4 reports two files and `inflight` buffers. Registered buffer bytes are the **same existing read payload**, now pinned, not extra data copies. `ring_mapping_bytes` sums requested mmap lengths; `ring_mapping_page_bytes` sums those mappings rounded to the host page size. The registered file table, buffer pin/ref metadata, kernel ring context and io-wq allocation costs are not measured: `kernel_extra_bytes=UINT64_MAX` explicitly means unknown. It is not an assertion of zero additional kernel memory. SQ/CQ entry counts are kernel-rounded totals across rings.

At 16/32 total slots, tiny tests observed successful fixed registration of 16/32 MiB and ring mappings totaling 16 KiB after page rounding. RLIMIT_MEMLOCK soft and hard were both 4,171,485,184 bytes. Registration charges/pins existing pages and can fault/touch them during setup; cold-start comparisons must include `setup_wall_ns` (which includes `register_wall_ns`). Warm comparisons must warm every backend consistently, so first-touch work is not hidden only for the fixed-buffer arm. These setup samples are not throughput results.

Destruction first joins/drains workers, explicitly unregisters buffers and files, destroys rings, then frees payload and closes ordinary file descriptors. Create failures clean up registrations already established on either ring. If explicit unregistration unexpectedly fails, cleanup aborts rather than claiming the payload is safe to reuse. Runtime ring fatal-error behavior is otherwise unchanged.

The previous root source/header/test/docs/library snapshot is `pre_registered_reference/`; its manifest binds SHA256. The tested candidate is preserved in `registered_candidate/`. Backend0/1/2/3 passed 15 tiny CPU-only tests each, backend4 passed 16 including restrictive memlock failure cleanup; backend3/4 also passed at 16 and 32 slots. Tests include repeated create/read/destroy, FD accounting, failed second-file open, short-read/EOF reuse, eight callers, data/gather parity, cache and event bounds. These are not full-corpus or E2E performance results. Final library SHA256 is `428d19801ea36dd5531d56cd045348f35aebe07f4014df3e3f7b23479258063c`; source `96e4224b04c50d3fe3e963ea8a938902c65ba8413e13654a4f5998673bbeff71`; header `8854256fed328125ebb339b965365cd1de6b3ba77c4b3ff9606df12e17599919`.
