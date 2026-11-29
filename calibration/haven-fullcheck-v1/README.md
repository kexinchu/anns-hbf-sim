# Full-library validation of b75df2a

This evidence closes the *tested integration* gap for workload-based compute,
streaming candidates, and two-frame page ownership. It does not close physical
calibration, general OCP compliance, or all fault/reset scenarios.

## Local full CHECK build

Fresh CMake Debug build with `-O2 -g`, `ANNS_FCFS_INDEX=CHECK`,
`ANNS_DEVICE_INDEX=CHECK`. The full EventLab library is built with both reference
check macros (flags retained). Eight CTests passed: frames, stream, workload
compute, compute bounds, payload lifecycle, symbolic online, real-byte online,
and distinct-query batches. Total host execution 10.96 s, not device latency.
The 41 output traces for new profiles match the prior indexed build exactly.

## Linux full-library ASan/UBSan

Host cloudsys01, isolated `/tmp/haven-frames-linux-b75df2a`, CPU only. Reused the
instrumented `/tmp/check-linear-linux/build/libhbf_eventlab.a`, built with `-O1
-fsanitize=address,undefined -fno-omit-frame-pointer -g` and Device CHECK.
Unlike the local build, its FCFS scan macro is not enabled. All 99 source/header
files in that library's overlay match the current local overlay byte for byte.
Current probe and payload contract compiled with ASan/UBSan and FP contraction
disabled. Library/binary hashes and linked sanitizer libraries are preserved.

Payload lifecycle plus frames, stream and compute contracts completed with exit
0 and no reported sanitizer errors. The 41 stdout/stderr/status triples (123
files) match the committed native references byte for byte; expected fault runs
remain failures or wrong-result negative controls, not successful simulations.
Raw Linux evidence is in linux-raw.tar.gz. The added archive contract verifies
exact member coverage, hashes and reference bytes; it is historical evidence
validation, not a substitute for rerunning changed code.

The earlier macOS ASan initialization failure remains in haven-compute-v1.
Linux success addresses the tested code scope without erasing that failed run.

## Limits and remaining work

No GPU or HBM timing measurement, no fitting, no paper-curve acceptance. Both
platforms share EventLab code; equality is cross-build consistency, not an
independent physical device oracle. Finite frame tests are bounded directed
cases, not a generic deadlock proof or reset/cancellation recovery validation.
The separate complete 4KiB CHECK long run is still active and unaccepted.

CI checked for b75df2a / 46257494856: faiss-closure success; CPU still running.
Do not conflate this direct Linux validation with whole-workflow CI success.
`hardware_calibrated=false`, `paper_curve_reproduced=false`, `performance_ready=false`.
