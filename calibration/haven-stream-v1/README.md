# Candidate-ready streaming model mac32-stream-v1

Baseline: 63160a9. Explicit opt-in `haven_online_probe slots page_qd mac32-stream-v1 layout ...`; numeric service and batch `mac32-v1` retain their semantics.

HAVEN §3.1 describes address generation, vector fetch, then candidate distance computation. https://arxiv.org/html/2603.01175v1 . This motivates a candidate-granular model; it does not specify our ready arbitration, buffering, or precise overlap timing. No OCP requirement for this near-storage compute policy is claimed.

## Change

Previously the online path waited for every page of a job before reserving compute. New mode schedules a candidate only after all its byte-spanning pages complete through HostDriver/DeviceDriver. Jobs share one serialized compute resource, using mac32-v1's explicit per-vector padded coordinate cost. Candidates discovered ready in a page callback follow input order; callbacks follow EventLab causal order. They reserve FIFO nonpreemptive work. Sort starts only after all candidate computations complete. Each candidate score commits transactionally; duplicates, unknown IDs, missing pages, nonfinite scores, mixed batch/partial-stream compute and premature selection/release are rejected.

This is a versioned parameter-model policy, not a claim that HAVEN implements this scheduler. Full page bytes still reside in a sidecar and are retained until job release. The 8KB ID/distance queue from the paper is NOT a raw-vector page-buffer budget. SRAM capacity/ports, reduction/fill cost, power envelope, HBM/PQ timing, reset/cancel recovery and physical calibration remain open. Existing float64 score evaluation is not a calibrated 32-bit MAC implementation.

## Evidence

- 6 online cases: 3 layouts, sequential and concurrent resources. u8-100 candidate 40 and f32-768 candidates span page boundaries.
- Independent reference enumerates required byte pages and reconstructs shared-server reservations from observed page completions. It does not call production readiness or cost helpers. All six show compute completing before media_done for at least one job.
- 6 batch/stream pairs preserve exact scalar distance/top-k results. Overlap is functional simulated evidence, not a performance result.
- 24 altered timing/missing-completion traces rejected. Dropped page fails closed; wrong-page injection exits normally but the independent result oracle rejects it (26 negatives total).
- Payload C++ contract now checks partial-stream transitions and cross-page gating, with scalar integer score reference; UBSan result retained. Full-library Linux ASan/UBSan included in CI, not yet claimed passed.
- Existing batch compute, symbolic online, and three real-byte layout regressions pass. Legacy output comparisons retained separately.

No fitting or acceptance-criterion changes. hardware_calibrated=false; paper_curve_reproduced=false; performance_ready=false. The independent full CHECK 4KiB run remains live, and is not replaced by this test.
