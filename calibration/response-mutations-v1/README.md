# Production response scheduling mutation validation

Two isolated DeviceDriver source mutations, linked against the same CHECK library:
1. release response_busy one picosecond after serialization ends;
2. select the last egress candidate instead of the accepted-order policy.

Each runs the real HostDriver->DeviceDriver->Host path with 32 parents,4096B,QD4,
16 initialized pages, twice through the page sequence, in both v2 and v3.
All four executions exit0, complete32 parents and satisfy the probe's final drain
checks. The older stage/duration/nonoverlap oracle accepts all four. The causal
queue reference rejects all four for wrong selection or an idle bubble. This is
not a crash/production-assert detection and not merely a changed observation file.

Production source is unchanged. The modified source, build logs, trace, outputs
and rejection messages are preserved; binaries/libraries omitted, hashes retained.
The long-run executable was not rebuilt or replaced. Native macOS CHECK validation;
Linux CI step added, not yet confirmed passing. Physical calibration remains false.
This does not establish that all scheduling defects, resets or retries are detected.
