# Unified bounded-pipeline reference

Baseline 0aa9b6c. The previous frame ledger accepted deletion of entire admission,
ingress/compute/sort/egress completion event classes. red.json and old-reference.py
preserve this actual diagnostic blind spot. Production simulation was unchanged.

The new reference combines active job slots, per-job frames (including in-flight
reads), page QD, page-consumer lifetime, shared compute scheduling, sort and shared
ingress/egress link reservations, results and final release. It derives candidate
readiness from byte-enumerated page requirements before looking at actual compute
reservations. Missing stages, unknown events, silent job release, early reuse,
wrong ownership and unexplained compute delay cannot be hidden by final counts.

Validation: six complete native traces and six archived full-library Linux
ASan/UBSan traces pass. 78 missing-stage/unknown/terminal mutations are rejected.
The live six-case finite-frame suite and its 32 negatives also pass. Its model
inputs, output bytes and physical timing parameters have not changed.

An isolated real-code mutant schedules stream-ready processing 1 ps after the
page completion callback instead of immediately. It exits 0, returns valid
results and drains; the old frame ledger accepts it. The new causal reference
rejects the unexplained readiness gap. The mutation build/source/output is
preserved, and the reproducer is added to CI. Initial mutation compilation used
an unavailable schedule_after API and failed; that log is retained separately.
The corrected mutant uses schedule_at(now+1); no production API was changed.

Immediate readiness and causal FIFO reservation are frozen model policies, not
OCP-mandated or physically calibrated behavior. Media completion times remain
reference inputs: this checker does not independently predict NAND timings.
No general reset/retry/cancel acceptance, no parameter fitting, and no paper curve
or hardware calibration claim. performance_ready=false.
