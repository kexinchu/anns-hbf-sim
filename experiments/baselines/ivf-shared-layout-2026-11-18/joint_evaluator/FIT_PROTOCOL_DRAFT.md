# Shared-objective finite fitting protocol — review draft

Status: algorithm specification only. No fitting authorized or executed by this document. The common evaluator passed 7,655 remote tiny tests according to the independent reviewer; the full-data smoke must finish before numerical budgets and this protocol are frozen. Header SHA remains `7e8b2b1410df8e0ab16c0216fe53f07016b471142256abe41b280b912d47a5b6`. This is one fixed-seed development comparison, not evidence of a new mechanism or an independent generalization result. The untouched 7,952 queries remain unread.

## Common state and budget

All arms start independently from the same full10M base-PCA grouping with its frozen trained-bank mapping. Use the same verified full32,768 training queries, candidate policy, five-record capacity and complete physical-slot permutation. The address space, original-record semantics and mapping-memory accounting are identical. This is the T2I unrestricted-map research control; no free transfer to the constrained 1B deployment is implied.

Score is lexicographic `(sum_query LB_ticks, sum_query distinct_pages)` using the existing evaluator. For nonempty queries, `LB_ticks=max(16320*max_bank+1024,16320+1024*max_channel)`; empty queries contribute zero. One tick is 1/6000 us. Never substitute page count alone, a sampled-query gain, or the greedy coloring cost. Full frozen event replay is separate from fitting and the proxy is not predicted latency.

Freeze one seed, 3819; no restarts, seed selection or test-selected checkpoints. The smoke determines one common affected-query budget W and a common remote wall/memory limit before any arm runs. Roughly 100 million affected-query evaluations is a proposal for feasibility review, **not a frozen limit or launch authorization**. Every trial, committed move and rollback is charged by its actual deduplicated affected-query count; objective-call count and wall time are separate counters. Reserve rollback capacity before committing moves. A secondary common objective-call cap is necessary because no-op/unseen proposals can have zero affected-query cost. Initialization and source/data I/O are reported separately and included in total runtime.

## One proposal-information contract

Use only base geometry/list membership, current page contents, immutable training incidences and current training resource counts. No validation/test candidate memberships or future query frequencies. Both coordinate and compound arms receive the same deterministic proposal bundles from the same information sources. Each bundle contains record exchange `(x,y)`, logical-page slot exchange `(a,b)`, and their composition. Components are always available to the coordinate comparator; compound does not obtain an exclusive donor-page or critical-bank oracle.

The exact finite generator must be frozen after source review: a round-robin mixture of (i) same-training-query record pairs, (ii) geometry-neighbor record pairs, and (iii) record/page exchanges chosen using current training critical-bank loads, plus a uniformly sampled legal exchange component to avoid exclusive restriction to co-access pairs. Record-neighborhood availability must be verified, not invented. If existing geometry neighbors are unavailable, remove that source for every arm before freezing. Preserve the generator version, fixed mixture, candidate-pool size and deterministic tie order. These details cannot be filled in after observing fit outcomes.

Bundles may be generated from current state, so sequences diverge across arms despite a common seed. This is a same-information/same-work comparison, not a claim of identical proposals. Archive generator counters and sampled bundle audit records so this distinction is visible. Do not spend an uncounted search over thousands of bank alternatives to obtain one nominal proposal.

## Three arms

**B: bank-only best-prefix search.** Grouping stays fixed. Candidate pools contain all legal whole-page slot-exchange components from the common bundles. This is stronger than simply rerunning the old greedy mapper: it directly optimizes the shared score and permits temporary regressions.

**C: coordinate best-prefix search.** Each pool includes both record-only and whole-page-only components. Evaluate all legal candidates in that finite pool at the current state and commit the candidate with the best resulting global lexicographic score, even if it is worse than the current score. Do not impose a rigid record-pass/bank-pass boundary: that could artificially block useful interleavings. This is the strong alternating-coordinate control.

**J: coordinate plus compound best-prefix search.** Use the same component candidates and additionally each bundle's compound. Otherwise use the identical candidate selection, locks, pass termination and rollback rules. Charge all scored candidates: J's extra neighborhood must consume more of the same work budget. J is not allowed to evaluate its component alternatives for free.

Keeping coordinate moves in J distinguishes a larger-neighborhood search from an arbitrary replacement that can only make compound moves. The frozen historical PCA+bank and SET+bank outputs remain external reference points; no historical map is silently overwritten or selected into these arms.

## Best-prefix pass and locking

At pass start save the global score and an empty move log, and generate one bounded active pool of bundles. Keep its unchosen components available throughout that pass. At every step rescore **all currently legal candidates in that active pool** against the current state; stale gains are forbidden. Ties use a stable tuple of move type and original IDs. Commit its best move. A record move does not remove its bundle's still-legal bank component. Keep the best global score achieved by any prefix, including the empty prefix. The end-of-pass state is that best prefix, not the final move and not the sum of individually favorable gains. Refresh the bounded pool only at the next pass, under the same RNG stream.

Maintain **separate record-ID and slot-swapped logical-page locks** for the remainder of a pass. A record exchange locks its two record IDs, but does not lock its containing pages against bank exchange. A bank exchange locks its two logical pages against further bank exchange, but does not lock their records. A compound locks both component resource sets. Thus two coordinate moves can realize the very same compound within a pass; page-wide cross-operation locking would artificially weaken C and is prohibited. This is candidate-restricted KL/FM-style search, not an exhaustive neighborhood or reproduction of a named prior algorithm. Reject candidates conflicting with their own operation's locks before scoring, and report rejection counts. Never draw unlimited replacements until a favorable unlocked proposal appears.

End a pass at its frozen maximum committed steps, exhausted legal fixed pool, or insufficient scoring-plus-rollback budget. Undo the suffix after the best prefix in reverse order, using the same evaluator. Reverse-order undo restores each move's exact post-commit state before its inverse. Record incidences are immutable; whole-page members are then restored; compound union includes the exchanged records on both sides. Therefore its affected-query set equals the original move's set. Reserve that measured cost and one evaluator call for each prospective commit's inverse. Check actual undo cost; a discrepancy triggers abort/audit, not free rollback. Reset both lock sets only at a pass boundary. Continue from the accepted best prefix using the same RNG stream; no reseeding or restart from the initial layout. Stop when W/call/wall limits are reached or a frozen maximum pass count is reached. Pass count and step/pool limits must be fixed alongside W before launch.

For trial scoring, a move's affected set can be computed cheaply from CSR to check remaining work before calling evaluate. This set construction consumes wall time and must be counted in generator/driver costs even though it is not a score evaluation. Never overshoot W by scoring a large candidate and retrospectively declaring it free. If the next pool cannot fit completely, terminate the pass and roll back; do not select only the favorable prefix of pool candidates.

## Driver boundary and reporting

The driver will load validated arrays, initialize one evaluator, generate bounded candidate pools, reserve scoring/rollback work, log all committed moves with before/after scores, maintain best-prefix state, and write one final layout to a fresh arm directory. An independent end-of-arm full recomputation and occupancy/permutation/hash audit is mandatory. Preserve partial/aborted artifacts; an incomplete arm is not a result. No validation-selected checkpoint or best seed is exported.

Required outputs: initial/final training objective, trial/commit/rollback counts and affected-query work separately, pass endpoints/best-prefix lengths, rejected-lock/duplicate/no-op proposals, generator time, evaluator time, total wall time, peak RSS, final capacity/permutation checks, exact source/config/input/output hashes. Record bank/channel maxima and page counts without presenting the lower-bound proxy as service time.

The first permitted experiment, if authorized after review and smoke, is these three arms once at the frozen budget. A proxy gain only justifies fixed-policy event replay and a resource feasibility check; it is not joint-layout benefit or end-to-end evidence. A later untouched-query qualification requires a separate freeze and authorization. No 7,952-query access occurs in this development experiment.

## Open decisions requiring review before code/fit freeze

1. Freeze feasible W, call cap, pool size, pass/step limits from the smoke; keep them common and allow budget for rollback.
2. Freeze the actual implemented proposal sources and mixture, including existing geometry data availability.
3. Verify separate operation-specific locks and reverse-order inverse-work reservation in driver tests, including a coordinate record-then-bank sequence realizing one compound. Never introduce cross-operation page locks only to make J look better.

No claimed coordination residual is valid merely because strict greedy alternation loses. It must survive this best-prefix comparator, comparable work, and the deployment/end-to-end constraints in `../JOINT_GROUP_BANK_MECHANISM_REVIEW.md`.
