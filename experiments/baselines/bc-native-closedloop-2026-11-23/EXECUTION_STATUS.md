# Execution status — 2026-11-23

## Final: execution and independent audits complete

Authoritative outcome: `RESULTS.md`, `FINAL_REVIEW.md`, and `final-analysis-v1/`.
444/444 revalidation,180/180 final timing,14/14 counter,34/34 profile cases completed.
All32 target/budget/concurrency/family cells passed all five confirmation repeats.
All218 selected/aux cases passed exact original-vector FP64 checks (1,895,040
distances); the10 independent anchors also passed. Three independent final
report reviews returned PASS. No more benchmark process is required or pending.

Raw archive is `evidence/final-native-results-v1.tar.gz`, SHA256
`a5e69b8541907c28a26d038c1d738434caa376baae04044304d5c3f0b6e23d36`.
It was verified and unpacked locally and on02. Original deployed indices and
raw outputs remain on01; original vectors/source/build artifacts remain on02.
Stop promotion of the old top-8/controller argument; no new HBF/FTL mechanism
has demonstrated a surviving strongest-baseline counterexample. GPU/HBF and
remaining compatible software combinations are explicitly outside this result.

Everything below is retained execution history, not current pending work.

## Current checkpoint: common-epoch revalidation running

All adaptive tuning grids have finished. Three fresh interleaved tune blocks now cover
146 concrete branch representatives (AiSAQ39, Starling37, Octopus33, PipeANN37), plus
six fixed anchors, for444 cases. The frozen matrix is `revalidation_v1.json`;
`run_matrix_v2.py` validates runtime/data fingerprints before and after native runs.
The live authoritative progress is on cloudsys01 under
`/home/kec23008/bc-native-closedloop-20261123/tuning-revalidation-v1/progress.json`.

`finish_native_confirmation.py` waits for this matrix, then freezes selection from tune
only and runs the predeclared five-block test1024, separate full-cohort counters and
profile32 matrices serially. It stops on any failed stage. Actual current phase is
`confirmation-supervisor-status.json` on that host. These stages are not considered
measured until their completion files and raw results exist and pass offline checks.

No test-based retuning is allowed. The CPU/SIFT1M/NVMe scope and unresolved device drift
remain; neither an HBF bottleneck nor a new controller benefit has been established.
The following paragraphs are retained historical checkpoints, not current blockers.

The user explicitly answered **“授权在 cloudsys01 测试”** to the exact request to copy the public-SIFT-derived indexes, queries and runtimes to cloudsys01 and run CPU/NVMe comparisons in isolated directories, keeping active NVMe footprint around8GB and preserving other data/settings. The earlier automatic-review destination block is resolved. No repeated permission request is needed for this scope.

Deployment is active: source hashes, runtime dependencies and destination index bytes are checked. AiSAQ compact/auto, Starling/C5 and current PipeANN are staged first; AiSAQ full-inline will be staged only within the same free-space guard. Shared cooperative lock serializes NVMe copies and all measured/probe runs. All formal selected configurations remain to be tuned and frozen using tune256 before test1024.

Earlier PREPARATION_REPORT.md and branch READY_RUN.md files document the pre-authorization checkpoint. They are evidence history, not current authorization state. The comparison contract and its evidence/quality/resource limits still apply.

Native NVMe preflight completed for AiSAQ compact/auto, Starling/C5 and Pipe PQ navigation variants: O_DIRECT, output distances, measured whole-process memory and CPU mask verified. Initial tune256 matrix completed all 48/48 configurations. Results: initial_rows_snapshot.jsonl (not final selected comparison).

Root started resident AiSAQ L/W/T refinement. Source audit found upstream BFS silently caps cached nodes at100k; requests175k/400k are therefore actual100k controls, not distinct resource allocations. Agents are implementing explicit sample-trained cache selection and correcting upstream page-cache training visit-counter indexing. Pipe exact CQE completion-length validation is being added to both measurement arms. All original binaries/results retained, and final timing/counter points will use verified replacements. Test1024 has not been used for configuration selection.
