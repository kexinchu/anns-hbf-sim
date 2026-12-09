# Native final-answer audit: aggregate findings

All computation ran on cloudsys01 using the same official Deep10M index, validation1024, nprobe32, top10, memdim128, high-accuracy LUT and drain_alpha1. An isolated `RaBitQ-SSD-audit` worktree adds only final-ID export after the batch timer stops. The original binary hash remains unchanged; compile flags match except source directory. Audit timing is not used for performance conclusions.

Two QD16 repeats have identical native recall0.95888672 and FP64 threshold recall0.95927734. Their result ID sets differ for one query, entirely an exact-distance tie. Their page counts differ601.471 versus600.615.

QD64 changes seven query result sets relative to QD16. Three differences are exact-distance ties; four are non-tie changes that each improve true-neighbor coverage. Native recall decreases to0.957421875, while FP64 threshold recall increases to0.95966797. The native evaluator cannot recognize arbitrary duplicate IDs outside its supplied GT10 rows, so strict-ID recall reverses the observed quality ordering.

This demonstrates tie changes and non-tie quality changes across queue depths. It does not prove that prior same-QD quality fluctuations were non-tie errors. Source review found deterministic query LUT construction and stored rotation loading, with no query RNG call identified. Asynchronous completion affects live thresholds every32 prefix records. The quantizer's error margin is approximate; drain_alpha1 is not a global exactness certificate. The original startup anomaly is preserved, with no fsync causality claim.

Detailed returned IDs, FP64 distances, source patch, original/audit hashes and run logs remain under `/home/kec23008/ivf-shared-layout-2026-11-18/native_ids_audit` and `sources/` on cloudsys01. Automatic approval review rejected copying the detailed per-vector comparison to the local workspace because it considered that sensitive data egress outside the remote-experiment authorization. No alternate transfer was attempted; this local document contains aggregate findings only.
