# QD128 response-prefix diagnosis and reference correction

Two 2048-parent 4KiB cases, QD128, initialized3072 pages, original frozen input
prefix; service-v2 and payload-v3. Separate indexed binary with optional trace.
The original full24704-parent CHECK run was neither replaced nor restarted.

Each stdout/stderr matches check-scan-v1's after-CHECK archive exactly, including
the event digest. Both executions exit0. This establishes equivalence only for
these prefixes; not full-long-run acceptance or physical calibration.

The original offline batched-time queue reference PASSED v2 but FAILED v3. Its
source, runner, failure log and invalid verdict remain preserved. Actual traces
have32/36 egress-ready events after same-time response-issue on that channel.
The all-ready-first assumption was unsupported across event rounds. No simulator
schedule was changed to satisfy the reference.

The corrected causal reference uses only ready records preceding each arbitration
in trace order; computes earliest service time from pending arrival times and
previous serialization, and priority from acceptance order. It matches262144
commands in total. This is a causal-trace consistency oracle, not an independent
simulation of readiness. A hand example and reordered same-tick readiness negative
lock the distinction. Existing idle-bubble and priority negatives still pass.

causal-verdict.json and contract.txt are the corrected result, distinct from the
original verdict.json=false. The complete long-run, external calibration and ANNS
performance gates remain open/disabled. No parameter fitting occurred.

Reproduction: build turnover_probe with indexed library, use input.gz with bytes4096,
QD128, init3072 and each mode, TURNOVER_EVENTS pointing to a fresh path. run.py
records this invocation but its reference import now resolves to the corrected
version; initial-reference.py preserves the failed version. Existing output files
are intentionally not overwritten by the runner.
