# Link fragment audit: missing evidence checks and rounding

Actual baseline production implementation: a1ec3d7. No simulated resource, timing, rate, protocol or fitting parameter changed.

**Reproduced defect in the test:** `checker-before.py` silently overwrote duplicate command/action events in a dictionary; adding a repeated final delivered event still passed (`red.txt`). The parser also ignored `done` and checked only the case count, allowing truncated completion evidence or duplicate valid scenarios to masquerade as full coverage.

The revised checker rejects duplicate command/action events, reversed/negative times, out-of-range channels, missing/orphan completion records, wrong final completion time and an incomplete/duplicate configuration matrix. Each link runs 12 actual DeviceDriver scenarios (3 grades x 2 control sizes x 2 fixed latencies), 1536 reads and 9 corrupted-trace controls. Both CTests pass. Raw stdout is gzip-compressed without alteration; stderr and source/executable hashes are preserved. These are test defects, not evidence of duplicate completion in the actual simulator.

Independent integer checks already compare every response duration and consecutive issue interval with ceil(service bytes*1000/GBps). The revised verdict explicitly reports the rounding boundary:

| SG2, 4096 B effective payload/channel | 64 individually rounded responses | One analytical parent rounding | Excess |
|---|---:|---:|---:|
| service-v2, 16 B response control | 54528 ps | 54469 ps | 59 ps |
| payload-v3 | 43584 ps | 43575 ps | 9 ps |

A page's responses serialize as 64 separate 64 B commands. Fixed latency is checked separately and does not occupy the serialization resource after issue duration. The one-rounding numbers are counterfactual analytical normalization, not the implemented host completion latency. The two physical channels overlap. These hot-cache fixtures contain no sense event and exclude cold-page behavior, retry, reset, PHY/flit packing and steady-state generalization.

This bounds the integer rounding contribution in these fixtures; it neither explains away the OCP 94/96 discrepancy nor provides a basis for an extra 16 B response charge. Existing service-v2 and payload-v3 are unchanged. No data used for fitting. hardware_calibrated=false, paper_curve_reproduced=false, performance_ready=false.
