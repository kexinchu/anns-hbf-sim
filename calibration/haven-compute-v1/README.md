# Workload-dependent compute model mac32-v1

Source baseline: 22941f8. Opt-in CLI: `haven_online_probe slots page_qd mac32-v1 layout ...`. Numeric compute_ps preserves the previous fixed-service mode. Symbolic page-only input is rejected for the new mode: page count is not candidate count.

## Evidence and assumptions

HAVEN v1 §3.1 reports 32 MACs, and §4.1 reports 1 GHz. Source: https://arxiv.org/html/2603.01175v1 . These facts alone do NOT specify squared-distance initiation interval, reduction latency, precision, SRAM port limits, or pipeline fill. This profile explicitly assumes one L2 coordinate per lane per cycle, no lane sharing across vectors, and zero additional setup/reduction/fill cost. It computes `candidates * ceil(dim/32) * 1000 ps`. The real-byte scalar calculation remains unchanged. This is a versioned sensitivity model, not a fitted or physically validated HAVEN reproduction and not a conservative bound.

The service duration now derives from each job's candidate count and layout before reserving the shared compute engine. It uses the same EventLab clock and media-completion dependency. Paper rerank-queue capacity and the sidecar page storage are different resources; this increment does not claim to model the latter's SRAM capacity or bus cost. HBM/PQ timing and power-constrained HBF supply remain separate gaps.

## Tests

- 6 online cases: 3 layouts × 1/2 job slots, different candidate counts, independent scalar distances/top-k and coordinate-group service costs.
- 1 same-page contention case forces actual compute waiting; reservation starts and finishes match a separate single-server reference driven by media readiness.
- 3 uniform-workload pairs have byte-identical stdout/stderr between the named profile and fixed-service mode.
- 18 trace corruptions (cost, start, ownership) and 3 invalid invocations rejected.
- 3072 workload sizes checked against explicit coordinate enumeration; 6 invalid bounds rejected. UBSan passed locally. Local ASan fails during runtime initialization (sanitizer_malloc_mac.inc:189), before test execution; failure/status retained, not a passing sanitizer result. Full-library Linux sanitizer tests added to CI, pending.
- Existing online fixed-service regression: 6 cases/33 negatives; real-byte integration: 3 layouts/8 negatives passed locally. These do not establish hardware timing.

No fitting, data-split changes, link accounting changes, or relaxed acceptance criteria. performance_ready=false, hardware_calibrated=false, paper_timing_validated=false. The separate complete CHECK 4KiB long run remains live and is not replaced by these bounded tests.

Pre-commit CI snapshot for 22941f8, run 46256400703: faiss-closure success; cpu in_progress. No whole-workflow success claim.

The six fixed-service stdout traces also match the previously committed haven-online-v1/final archive byte for byte (legacy-archive-diff.json).
