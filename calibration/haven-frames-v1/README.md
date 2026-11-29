# Explicit two-frame per-job streaming model

Baseline: ef18d5a. Opt-in CLI mode: `mac32-stream-frames2-v1`. Legacy stream and batch modes remain unchanged.

The prior streaming path retained every raw page until whole-job release. This version charges a frame before submitting a page read, holds it through response delivery and all consuming candidate computations, then reclaims it. Shared and straddling vectors keep every needed page until the last consumer finishes. A delivered-page history survives reclamation, so a late duplicate cannot be mistaken for a new fill. Each active job has two frames; in-flight pages count against the same limit. At most 32 jobs means at most 64 such frames. Input candidates/layouts remain bounded as before.

This is an explicit model budget, NOT HAVEN's 8KB ID/distance queue and NOT OCP's per-bank page buffers. Real page bytes remain a host sidecar; memory allocator, SRAM ports, transfer energy, precision footprint and timing are not calibrated. Two frames suffice for these layouts' at-most-two-page vectors with sorted unique page submission in the tested fixtures; no generic deadlock-freedom theorem is claimed. The shared waiting FIFO can cause head-of-line blocking; this policy is preserved and not called optimal. No new link or sense parameters.

## Evidence

- 6 online cases: u8-100 (130 candidates), u8-128 (97), f32-768 (16), two jobs with reversed candidate order; slots/QD=(1,1),(2,4).
- Every case reaches exactly two outstanding+resident frames per job and finishes with zero frames. All answers match the corresponding unconstrained streaming run and an independent scalar/full-sort reference.
- Independent ledger enumerates byte-level page consumers, checks reservation before response, release only after last compute, and final conservation.
- 24 mutated release traces rejected; 6 actual unconstrained traces rejected specifically for exceeding the two-frame budget; dropped-page and wrong-page injections detected: 32 negative checks.
- C++ lifecycle test covers a shared page held by an unfinished straddling vector, exact retirement sets, duplicate delivery after reclamation, and post-selection/release rejection. UBSan log retained.
- Prior streaming, batch compute and real-byte payload tests rerun; exact old-output comparisons stored. Linux full-library sanitizer integration added to CI, not yet a passing result.

No fit performed. hardware_calibrated=false; paper_capacity_validated=false; performance_ready=false. This does not close reset/cancel recovery or physically calibrated HBF/HBM integration.
