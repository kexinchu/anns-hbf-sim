# Source-only ordinary placement wrapper

`fit_bank_1b_frozen.py` and `run_bank_1b_frozen.py` are prepared but unexecuted. The frozen library `bank_page_incidence.py` remains byte-identical to its synthetic parity-tested version. No calibration copy, observer, search expansion or new placement objective is introduced.

Root execution freeze must contain:

- `authorized_fit: true`, `policy: ordinary_compact_union_then_unchanged_greedy_v1`, `cpu_threads: 1`;
- explicit `memory_bytes` (proposed 16 GiB), `wall_seconds` (at most 21600), `output_bytes` (at least 512 MiB), `minimum_mem_available_bytes` (at least memory limit plus 2 GiB), fresh absolute `output`;
- exact `sources` dictionary for the two new scripts and the unchanged library;
- `paths` keys `b_complete`, `b_launch`, `b_audit`, `membership`, `inventory`, `preflight`, `tiny_provenance`, `tiny_result`, `csr_offsets`, `csr_ids`, `csr_pages`; exact absolute input-path hashes in `inputs`;
- `tiny_pass_reviewed: true`; the child additionally checks actual synthetic PASS fields, return code and library provenance.

The watchdog makes one fresh output directory, verifies available RAM, launches the child in its own process group and records PID. It checks elapsed time, RSS and output size; kills the entire group on a limit; preserves logs and failure; never restarts. The child enforces address-space/CPU/alarm limits too. A six-hour limit is protection, not a runtime estimate. Preflight reports 17,581,395 Python placement decisions and 27,802,452 incidences; one full execution avoids repeating complete membership construction and sorting for a separate calibration, but its runtime remains unmeasured.

The child binds completed B and independent audit, converts only the first 1917 CSR rows, and destroys namespace/ordered conversion arrays before placement. No evaluation outcomes, masks or per-query candidate files are opened. Integrity hashing of the shared page file includes eval bytes and is explicitly distinguished from fitting. Evaluation will be a separate future script after final freeze and independent map audit.

The fixed affine/XOR union is selected by unchanged `choose_compact` using the declared training resource proxy and deterministic identity-first tie policy. All scores/rejections/duplicates and selected parameters are saved. Greedy remains unchanged, with its original membership priority, cost, quotas and tie policy. Library/full-wrapper permutation checks and untouched identity are verified; output is a full uint32 directory. CSR conversion, compact selection, greedy, extra permutation checks and training proxy cost have separate timing/RSS records. Final source/input/freeze hashes are checked again.

Any resulting virtual service gain is an ordinary placement result. Deployment still needs equal-budget implicit versus compact-content paid directory versus trained directory; full directory allocation before native arena sizing; actual crossing-fragment assembly and descriptor costs; a physical rewrite or paid translation; and matched-quality precision alternatives including the still-missing 7B comparison. Neither this finite compact family nor greedy establishes a globally strongest layout, a new mechanism, or an end-to-end benefit.
