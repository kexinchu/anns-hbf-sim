# Independent fit-control review

Status: source review and finite remote control tests PASS. No full fit was launched by this reviewer.

Reviewed `fit_control.hpp` SHA `4bae840f65949c2410ff5bc394baf1033d9392fb70204c894918ca2b8095e124`, against unchanged `joint_score.hpp` SHA `7e8b2b1410df8e0ab16c0216fe53f07016b471142256abe41b280b912d47a5b6`. Test source SHA `398d22a4e51a9a8f0da477e37bdabec0c894a5adda0642e14ef69f22c848c1e3`.

The geometric fallback draws only same-label members of the immutable original page, including the starting record. Canonicalization precedes lock checks: a compound reduced to one coordinate takes only that coordinate's locks. Separate record and logical-page locks allow a coordinate sequence to realize a compound. Same-bank page swaps are omitted as resource-equivalent operations, not literal address no-ops.

Every step rescans the complete legal candidate pool. Selection permits a worsening move, records the global best prefix including the empty prefix, and reverses the suffix. Preflight reserves all trial work, the largest possible selected commit plus inverse, and all existing undo debt; calls receive the corresponding reservation. The reverse undo sequence restores the state needed for each recorded affected-query count. Tests cover negative moves, retained earlier prefixes, rollback budget boundaries, no partial pool scoring, coordinate/compound equivalence, mixed-label fallback, and deterministic B/C/J runs.

Tests ran only on cloudsys01 using `g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic`; exit 0 and `pass:true`. Remote evidence: `/home/kec23008/ivf-shared-layout-2026-11-18/joint_evaluator_review_v1/control_tests_v1/`, including result, compile log, compiler identity, source hashes, and source/result-bound `compile_provenance.json`. These are control tests, not optimization results or coverage evidence.

The full adapter exports `physical[logical]`, independently reconstructs the full-training objective and occupancy, and writes both component mappings for the wrapper to verify. The reviewed wrapper independently recomputes the objective, checks composition and exact physical permutation, bounds resources, binds input/source/test hashes, and preserves failed arms without restart.

Interpretation limits: `ever_moved_records` and `ever_move_query_coverage` include moves subsequently undone; use the separately reported final-change coverage for retained effects. Wrapper wall time includes independent post-run auditing and must not replace native fit time. Full-pool rescoring is candidate-restricted FM under the frozen work budget, not a claim of globally strongest FM or convergence. The objective remains a resource lower-bound proxy rather than modeled service latency or measured E2E.
