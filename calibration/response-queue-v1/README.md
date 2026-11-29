# Independent response-server oracle

An offline single-server-per-channel reference predicts every issue identity and
picosecond from egress-ready times and accepted-order ranks. It does not consume
observed issue times while scheduling. Four retained fixtures (v2/v3,256/4096B)
match for all4352 commands; the live observer contract also calls the new oracle.

Hand example distinguishes accepted-order priority from readiness FIFO and checks
independent channels. Four injected 1ps idle bubbles preserve service duration,
command stages, and nonoverlap, and PASS the earlier interval oracle, but FAIL the
new work-conserving reference. A wrong-priority mutation also fails.

Scope: read-only, normal responses, fixed serialization, the retained bounded
fixtures. All same-time ready arrivals are considered before arbitration in this
offline convention; agreement here does not establish equivalence for arbitrary
EventLab event-phase ties. It does not cover reset/retry/priority policies, nor
identify accepted-to-egress delay causes. No production scheduling changed.
This is execution-model consistency, not physical link calibration. No fitting;
performance experiments remain disabled. Long CHECK and CI remain separate.
