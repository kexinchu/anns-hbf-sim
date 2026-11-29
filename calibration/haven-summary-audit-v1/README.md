# Independent summary accounting

The old comparator accepted five actual common-mode corruptions (red.json): elapsed +1 ps, accepted commands +1, performance_ready=true, boolean false as exit status, and timed_out=true with exit 0. Both compared directories were the same corrupted copy, so byte equality supplied no protection.

The new check requires a strict success status and diagnostic schema, keeps performance_ready false, verifies type-sensitive frozen model equality, derives elapsed from the observed trace timestamps, and derives command count from the frozen aligned 4096-byte pages split into 64-byte reads. Accepted, delivered, response-issue, rx-arrival, handoff and egress-ready must all conserve that count; sense/cache and completed-sense counters must balance, and initialization programs must stay outside measurement.

All 24 complete archived eligible traces still pass the separate lifecycle oracle and summary audit. Fourteen negative checks pass, including ten common-mode corruptions. Twelve actual CHECK executions pass the strengthened runner, with unchanged frozen inputs and no parameter fitting. The unknown-root-field/schema rejection was added afterward and verified over all 24 archived full traces; it changes no simulator behavior.

This is a frozen read-fixture accounting oracle, not a generic protocol oracle. The 4096/64 split is fixed by this fixture; it is not inferred from measured bandwidth. executed_events and otherwise unvalidated internal counters receive only type/range checks, not an independent exact event reconstruction. No HBF hardware calibration, OCP-wide conformance or paper curve reproduction is claimed. The previous original-CHECK long comparison continues independently; this increment does not mark it complete.
