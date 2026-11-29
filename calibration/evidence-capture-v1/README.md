# Preserve subprocess failure evidence

New scripts/evidence_process.py captures stdout/stderr and exit/timeout/launch
status before returning or propagating exceptions. Prefixes are single-use;
an interrupted controller leaves running=true/exit=null, not success. Stream
writes precede terminal status. This helper never declares simulation validity.

Actual short Python processes verify exit0, exit7, checked exit9, timeout with
flushed partial stdout/stderr, and missing executable. Two overwrite attempts
are rejected without modifying original evidence. This is not a durability/fsync
or disk-failure recovery guarantee.

Both production-source mutation runners now use it. All ten runs reexecuted;
compressed event traces, stdout and stderr exactly match their previous runs.
New terminal status records and comparison manifest retained. No simulator change.

Historical response-prefix-v1/run.py remains immutable: its timeout branch saved
status/sidecar but did not retain captured stdout/stderr. Its actual archived
runs did not time out. This new helper covers the two current mutation runners;
it is not a claim that every historical or future runner is already migrated.
performance_ready=false; physical calibration remains unproven.
