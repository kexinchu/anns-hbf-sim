# Online EventLab media admission and downstream backpressure

This is a CPU functional fixture of online media feedback. Unlike `haven-pipeline-v1`, media requests are no longer completed in advance: slot admission reserves ingress, ingress completion enqueues actual 4KiB reads, and HostDriver logical page completions unblock compute only after every page of that job completes. All stages run on the same EventLab EventQueue. Slots remain occupied until egress completion. The global page-QD limit includes all jobs and refills only on completion.

## Explicit model choices

This version uses FIFO **reservations at readiness callbacks**, separate MAC/sorter free timestamps, and one shared ingress/egress reservation timeline. Equal-time callbacks follow EventLab event order. It is not claimed equivalent to the prior Python scheduler's ready-time/ID arbitration. Both are named, uncalibrated policies; old artifacts remain unchanged.

Three jobs each request three pages, including repeated pages across jobs and distinct banks. Geometry is 1 channel, 1 die, 2 banks, 256 pages/block and 8 blocks/bank; these are fixture dimensions, not HAVEN topology. Sense is 2720000 ps, payload-v3 accounting and remaining EventLab defaults. Ingress/egress are each 1000 ps, sort 36000 ps; compute duration is a command argument. These are synthetic phase costs, NOT measured MAC or sorter timing or bandwidth-derived communication costs. Symbolic content token 7 is checked by the real HostDriver/DeviceDriver path. This C++ probe does not yet execute distance arithmetic, move byte payloads, or implement a near-storage hardware interface. Earlier independent packed-vector and sorter fixtures supply separate functional evidence, not automatic proof of the combined online data path.

## Evidence

Six runs cover 1/2 slots, page QD1/4 and short/long compute. Independent trace checks enforce parent IDs/pages, QD, slot lifetime, all-page aggregation, stage precedence and nonoverlapping shared resources. Thirty-three negative cases cover corrupted traces and rejected inputs. A causal control changes only compute from 1000 to 10000000 ps: with one slot, first-job media completion is unchanged; job 1 admission shifts by 9999000 ps and job 2 by twice that amount. Thus downstream cost actually delays future media issuance instead of only shifting reported completion times.

This closes the replay-only media-admission gap for this fixture. It does not close online payload/frame integration, candidate arithmetic integration, failure/cancel/reset across these new stages, paper topology/curve matching, or physical calibration. No performance gate is changed and no fit is performed. The tests are development evidence, not held-out calibration.

Reproduce:
```
python3 tests/haven_online_contract.py build/haven_online_probe /tmp/haven-online
```

`results/` and `sanitizer/` retain pre-parser-hardening observations (30 negative checks); `final/` and `sanitizer-final/` are the final strict-integer implementation (33 checks). The additional cases reject trailing characters, a leading sign, and a slot count that would wrap a 32-bit integer. Source/binary provenance accompanies the final artifacts.
