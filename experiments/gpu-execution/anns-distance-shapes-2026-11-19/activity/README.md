# CUPTI activity collector, CPU-prepared

This collector uses the installed CUDA12.4 header's documented layouts. Its `cupti_activity.h` explicitly maps CONCURRENT_KERNEL to CUpti_ActivityKernel9 and MEMCPY to CUpti_ActivityMemcpy5. Compile API version22 is asserted and must match runtime cuptiGetVersion before enabling. Actual header/library/source hashes are saved during CPU compilation.

The collector enables only CONCURRENT_KERNEL and MEMCPY activities. It collects timestamps, kernel names, launch geometry, registers/shared/local storage metadata, and transfer bytes. These are activity records, not performance counters. It does not request NCU permissions, read hardware DRAM counters, infer achieved GPU utilization, or bypass an activity permission error.

No GPU execution is implied by source compilation or ldd. GPU tests require the assigned GPU1 window. Calling `Activity.start()` may initialize CUPTI; do not run it during another agent's GPU work.

Use once per process, after warmup and an explicit synchronization. Output path must be new, under `/dev/shm/kec23008-anns-distance-shapes-20261119/`. Existing logs are never overwritten.

```python
import sys
sys.path.insert(0, '/dev/shm/kec23008-anns-distance-shapes-20261119/activity')
from activity import Activity
# Construct/warm method first, outside collection.
cp.cuda.runtime.deviceSynchronize()
a = Activity('/dev/shm/kec23008-anns-distance-shapes-20261119/t2i/activity_case.jsonl')
a.start()                         # stop immediately on failure; preserve JSONL
try:
    a.mark('CPU_queries_begin')
    answer = run_actual_path()    # can replace existing --profile profilerStart range
    cp.cuda.runtime.deviceSynchronize()
    a.mark('CPU_top10_complete')
finally:
    cp.cuda.runtime.deviceSynchronize()
    a.stop()                     # disables kinds, forces flush, rejects drops/errors
```

For `stage_driver.py`, either capture the final full-core execution in a separate diagnostic process, or bracket the whole stage run and add labels before each stage. If collecting all stage repeats, do not call their combined activity sum a single-query endpoint. The preferred T2I example driver is `activity_driver.py`, which captures one warmed actual CPU-query-to-CPU-ID path at the selected B and checks its route and top10 against saved outputs.

Any nonzero API result is recorded and stops the requested collection. Buffer drops, missing timestamps and record-parse errors invalidate completeness. No retries with elevated privilege are implemented. A complete log with zero kernel records does not establish successful capture and must also be rejected by analysis.

Activity duration sums may double-count overlaps. `analyze_activity.py` reports both sums and the union of active kernel intervals, plus an interval gap only within the first-to-last activity envelope. That gap is not automatically a CPU/API bottleneck. This collector deliberately does not enable runtime/driver API activities. Category labels are heuristic based on kernel names and raw per-name records remain available.

Profiled durations include activity instrumentation overhead and are diagnostic. They do not replace the ordinary benchmark timings. Kernel names can show which implementation ran; names alone do not establish actual Tensor Core instruction count or achieved utilization.
