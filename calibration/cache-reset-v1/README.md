# Full-path reset under cache/egress contention

Eight cases cross service-v2/payload-v3, warm CSR reset/power-loss injection,
and reset while both cached pages are pinned or while replacement sense runs.
The complete HostDriver splitter, DeviceDriver queues, bounded one-slot egress,
cache leases, response delivery and host completion aggregation are exercised.

The independent Python oracle derives trigger times from the declared integer
request/response service budgets, checks two protected slots and one egress slot
at reset, requires each old parent exactly once with failure, and each new parent
exactly once with success after the old pipeline drains. Both drain checkpoints
must have zero cache/egress ownership. Recovered physical page tokens are checked
against independently computed content/address values, including uint64 wrap.
Eight cases pass; 56 corrupted records are rejected. Native CHECK output matches
Linux full-library -O1 ASan/UBSan output byte-for-byte; flags/hashes are retained.
The four cache CTest contracts pass. No production timing/model change is made.

Initial probe incorrectly required cumulative workload_success after deliberately
failing old requests, even though all recovered reads succeeded; that failed run
is preserved. A separate pagewise initialization attempt failed during warmup
and was discarded, not counted as a reset result. The final setup uses one
contiguous initialized workload. Its tokens are address-specific already;
content=7 does not imply identical physical page tokens.

Limitations: read-only traffic after durable initialization; no in-flight-write
uncertainty coverage here. Explicit cancellation and unrelated-die isolation are
not covered by these cases. 10us response delay and 1000ps functional recovery
are synthetic test settings, not OCP/physical measurements. Cleanup callbacks
after power-loss are simulator ownership reclamation, not powered hardware
continuing to execute. Zero-time symbolic cache-to-egress transfer remains
uncalibrated. Performance and paper/physical calibration gates stay closed.
