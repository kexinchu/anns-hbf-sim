# Full original CHECK comparison completed

The existing process was followed to completion without restart. Original CHECK completes all 24 paired cases with exit 0, 51 negative checks and 12 wrong-policy rejections under an explicitly recorded 1800-second host allowance. Default FIFO remains byte-identical to the original frozen cache-concurrency inputs/results.

All 24 complete eligible stdout/stderr outputs match both the ordered-merge CHECK archive (haven-page-check-v2/merge-check) and the indexed archive (haven-page-policy-v1) byte for byte. The current independent lifecycle and summary accounting verifiers were rerun on all results, including the strengthened exit-status, elapsed and 64-byte command-conservation checks. Three common-mode +1 ps mutations at the final vector_compute of large f32 cold/preread and u8-128 preread traces are rejected independently, rather than merely by comparing two files.

The old 180-second timeouts and the v2 partial snapshot remain unchanged. Completion closes the full old/new/production build comparison for these frozen cases. It does not establish an execution-speed ratio, arbitrary-QD progress, independent physical media timing, HAVEN curve reproduction or hardware calibration. No simulated parameters, resource budgets, arrivals or criteria were relaxed. Performance remains disabled.
