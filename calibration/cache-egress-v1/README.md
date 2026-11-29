# Complete-driver egress ownership differential

Real HostDriver splitting, DeviceDriver queueing/cache/sense/response and host
completion aggregation execute four cases: service-v2/payload-v3, one/two egress
slots. Warm pages A and B, then submit independent A(128B), B(64B), C(64B).
The host can interleave fragments; the reference tracks observed command IDs
and distinct page ownership rather than assuming parent ordering. Payload token
checking and both host/device drain checks are performed by the probe.

The Python oracle maintains separate result leases and egress entries, requires
64 payload bytes per response slot, checks every exported snapshot, derives
initial arrivals/first cache completion/first response delivery from integer
service budgets, and requires one 2.72us C sense. With one slot, both pages are
pinned until first delivery frees an egress slot; C starts at the next result
transfer, before that result is delivered. With two slots, C starts before the
first delivery. This discriminates cache-to-egress release from release only
at final delivery. End counters must drain to zero. Four cases pass, and 28
corrupted traces are rejected.

Two actual DeviceDriver source mutants (zero cache-access delay; metadata
reservation for payload) execute all four cases to completion without runtime
errors, but fail independent timing/resource ledgers. They are not merely crash
or nonzero-exit controls. Native CHECK and Linux full-library -O1 ASan/UBSan
traces match exactly. Initial combined CTest had an unbuilt old cache_overlap
probe; its failure is retained, and all three cache contracts passed after
building that executable. New production simulator behavior is unchanged.

10,000,000ps response fixed latency deliberately creates contention; it is a
synthetic test setting, NOT measured OCP/HBF latency. Existing zero-time symbolic
cache-to-egress transfer remains an uncalibrated assumption. This is a directed
normal-path race test, not a reset/cancel race proof or physical validation.
No fitting or ANNS performance experiment is performed. Full random CHECK replay
continues separately; no success is inferred here.
