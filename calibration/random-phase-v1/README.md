# Submission-cohort phase diagnostic

Immutable random-window-v2 indexed traces reanalyzed, no new simulation or fit.
All 98,816 parents assigned by per-page chronological cursor. Sense-free owner
sets agree with the separate existing brute-force ownership/FIFO-residency audit;
aggregate latency agrees with raw parent intervals. Nine malformed traces rejected.
The hand-derived two-parent example checks the phase arithmetic independently.

Phases: parent submission -> sense issue; sense issue -> sense finish; sense
finish -> parent completion. No-sense parents are a separate category, not zero
latency. A no-sense record alone is NOT proof of valid caching: residency is checked
by the other audit on these complete archives. Only no-same-page-overlap fixtures
are supported; overlap or tied ownership boundaries are rejected.

Each reported cohort is 3072 consecutive SUBMISSIONS, not a completion window.
Values are sums; divide by 3072 for per-parent contribution, including miss-free
parents separately. For 4KiB, first-to-eighth post-sense contribution falls from
82.3475 to 60.4317 ns (v2), 66.1879 to 48.1020 ns (v3); misses fall 3072 -> 3069.
These are descriptive changes in the simulated trace, NOT physical observations
or causal identification of egress/Core contention. Pre/post encompass multiple
stages. This narrows the next instrumentation target to the post-sense path but
cannot replace the frozen completion-window criterion or complete CHECK runs.

The original failures remain failures. Performance and hardware-calibration gates
remain false. No production scheduling, timing, arrival, protocol or parameter
changed. Full 4KiB CHECK remains a separate live run at this archive creation.
