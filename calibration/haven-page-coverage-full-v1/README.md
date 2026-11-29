# Page coverage optimization: extended verification

Code under test: 933bc2afe0c34f957653e6d75b21686e0fef45f1. No model tuning.
This directory extends haven-page-coverage-v1 without replacing its smaller evidence.

Fresh CPU FAISS closure: retrained the actual Faiss 1.16.0 IVF-PQ index using the
existing frozen seeds and NumPy 2.4.6; searched separately generated queries, fed
native candidate IDs and real vector bytes through EventLab, and compared exact
reranking against scalar integer distances. This is a fresh execution of the same
functional fixture, not an independent dataset, hardware run, or calibration holdout.
The serialized index round-trip also preserves candidates. 21 negative checks pass.
At 32 candidates, Recall@10 remains [0.2,0.0] for nprobe=1 and [0.4,0.4] for nprobe=4.
At 128 candidates, Recall@100 is [0.65,0.59]; at 512 candidates it is [1.0,1.0].
The latter is only this 1024-vector synthetic library, not BIGANN-1B evidence.

The two separate 128/512-candidate archival replays preserve full traces exactly.
They reuse old Faiss outputs and are not counted as fresh training or physical data.

The CI sanitizer build and test selection now explicitly include the new
haven_page_coverage_contract target. The native macOS ASan runtime failed during initialization (exit 134), before
test execution. That failure is preserved. A Linux ASan/UBSan run is recorded
separately for the standalone payload component; it does not claim a complete newly instrumented
EventLab execution. GitHub full-library sanitizer status must be checked separately.

Fit remains empty, all source/physical parameter gaps remain open, and
hardware_calibrated=false, paper_curve_reproduced=false, performance_ready=false.

Full matrix: 24 paired cases (48 simulator executions), 51 negative checks,
12 wrong-policy rejections. Both default and eligible traces/diagnostics match
the frozen pre-optimization archives. Complete eligible traces additionally pass
the independent lifecycle and summary-accounting auditor. No host timeout was
changed, and no old failed or partial run was overwritten.

Linux component sanitizer exits 0: 36 fixtures and 258 rejection checks pass,
with empty stderr. This does not supersede the separate full-library CI gate.
