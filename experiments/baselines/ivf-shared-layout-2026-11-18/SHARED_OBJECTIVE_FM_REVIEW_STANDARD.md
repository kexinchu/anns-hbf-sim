# Minimal credible shared-objective FM control

Design review only. No driver or fit is implemented here. The model agent owns the main protocol. Full-training initialization and tiny evaluator checks are feasibility evidence, not optimization results.

Use the same frozen PCA physical starting layout, full32768 training candidate trace, capacity and exact lexicographic joint score for coordinate and compound searches. The existing7952 reserved public queries must not enter fitting, proposals, stopping or parameter choice. Preserve the existing PCA/SET/metric combinations as external controls; T1024 remains a diagnostic.

## Candidate-restricted KL/FM baseline

1. Before validation, freeze the training-driven record-pair and logical-page-pair proposal sources, their seed, active-pool size, replenishment rule and pass/work limits. A compound proposal's record and bank components must also be available to the coordinate control. No future-cohort information supplies proposals.
2. At each step, score every currently legal move in the active pool against the current state using the shared evaluator. Choose the move with the best resulting global lexicographic score, with deterministic ties, even when it worsens the current score. Recompute or correctly invalidate cached deltas after state changes; stale gains are not legitimate.
3. Maintain separate locks for moved record IDs and logical pages whose physical slots have been swapped. A record move does not automatically lock its pages against a subsequent physical-slot move; a bank move does not automatically lock its member records. Otherwise an artificial lock rule could prevent the coordinate baseline from implementing the two components of a compound move.
4. Record the best global-score prefix, including the empty prefix. End the pass at its frozen work/move limit or when no legal candidates remain. Undo the suffix after the best prefix in reverse order. Reset locks for the next pass. The retained output cannot be worse than that pass's initial state.

This is a bounded, candidate-restricted FM/KL-style control, not a complete reproduction of a published declustering optimizer. Its credibility requires best-of-pool selection and temporary worsening plus rollback; choosing arbitrary random bad moves is not an equivalent strong baseline. The pool and proposal source can still limit strength, and must be reported.

## Work and fairness

Count all scored alternatives, including rejected moves, commits and evaluated inverse moves, by unique affected-query updates and wall time. The existing evaluator recomputes a trial when committing it, so both calls are charged. Also report initialization, proposal generation, affected-set collection, memory and total wall time; the current counter does not alone characterize all overhead.

Reserve rollback work before consuming the pass budget. In reverse-order rollback, each move is undone from its own after-state, so the already measured affected-query count provides the corresponding undo debt for this representation. If the interface cannot determine the next call's work before evaluating it, predeclare a bounded final-call overrun rule and report actual work; never skip necessary rollback to appear within budget.

Compound search has a larger neighborhood. Give it the same component proposal sources and affected-query work budget, and report actual scored proposals and runtime separately. A win after more search or stronger proposal access does not establish a coordination barrier. Conversely, an advantage from cheaper joint evaluation of overlapping affected sets is an optimizer implementation result unless independently tied to a distinct systems requirement.

All methods must be frozen before untouched-query evaluation. A lower training proxy is not measured HBF latency; fixed-policy service replay and the deployment-compatible end-to-end boundary remain separate gates. Do not choose the best implementation or budget on the reserved cohort.

## Review of root's FIT_FREEZE_V1

The frozen three-arm specification satisfies the core comparison requirements: shared component information, full-pool rescoring, separate operation locks, rollback debt reservation and accounting, negative intermediate moves, global best prefix and output coverage reporting. Its fixed100M affected-query budget is finite effort, not convergence or exhaustive FM strength. The larger J pool spends more of that same budget per selection step; report the resulting committed/retained moves rather than equating pass counts.

One geometry-source clarification was raised before implementation: base-PCA global tail packing can put different original IVF labels on one original page. Falling back to a random member of x's original page does not alone guarantee a same-label pair. A bounded same-label fallback can choose uniformly among that page's members whose label matches x, including x; otherwise the protocol must explicitly permit cross-label fallback. Apply the identical frozen rule in all arms. Same-bank whole-page swaps are resource-equivalent for this objective, not literal physical-address no-ops; omitting them is a shared search restriction.
