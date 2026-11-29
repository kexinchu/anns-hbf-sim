# Turnover event sidecar

Optional TURNOVER_EVENTS emits the existing device trace to a separate JSONL.
No event or transaction fields, schedule, parameters, or main output changed.
A preexisting/empty/unopenable destination fails; write/flush failures fail the run.
This is not a concurrent-writer locking protocol.

Four cases: service-v2/payload-v3, 256/4096B, QD4, initialized16 pages, addresses
0..15 repeated twice, 32 parents each. These are bounded observer/link validation
fixtures, NOT steady-state curves or hardware calibration.

All four uninstrumented/instrumented stdout+stderr pairs match byte for byte,
including the complete trace digest. Four pre-change/new binary pairs also match.
Independent oracle checks 4352 handoff/arrival/accepted/egress/response/delivered
chains, serial response occupancy per channel, request/response integer timing,
and same-tick media/cache readiness under frozen ideal Core. Sixteen altered
traces rejected; four existing-path and one missing-directory negative pass.
Existing turnover contract rerun. Native macOS CHECK core, -O2 -g assertions.

Build used the existing CHECK library with a separate /tmp/turnover-stage-probe
output; the active long-run executable was not rebuilt or replaced. Source and
both binary hashes retained. This test does NOT join command identity to parent
identity or divide accepted->egress into individual bottlenecks. Sense finish is
buffer-ready after Core transfer; only the frozen ideal Core makes it coincide
with sense-media-finish. Finite Core timing must not reuse that equality.

Performance_ready=false, hardware_calibrated=false. Prior full CHECK run and CI
still pending at creation. All old calibration archives remain unchanged.
