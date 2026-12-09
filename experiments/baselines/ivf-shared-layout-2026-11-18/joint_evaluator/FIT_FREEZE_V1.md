# Shared-objective development control: frozen implementation choices

Root decision after the independent tiny tests and full-training scale smoke passed. This file resolves the open implementation choices in FIT_PROTOCOL_DRAFT.md. Implementing and remotely testing the driver is authorized. Fitting must wait for independent driver review and tests; no fit has yet run. No confirmation queries may be accessed.

## Scope and budgets

Run the three specified B/C/J arms once, independently from the same frozen PCA trained-bank map and full 32,768-query training trace. Retain PCA, SET+bank and metric+bank as existing external references. The shared objective and operation-specific locks are exactly those in the draft. These are unrestricted-map T2I development controls, not deployable 1B configurations or novel optimizers.

Each arm uses seed3819, at most 100,000,000 affected-query score evaluations, at most 10,000,000 evaluator calls, at most100,000 passes,16 bundles per pass, and32 committed steps per pass. All trial/commit/undo costs count. Use one CPU thread,8GiB address-space limit,30-minute process safety timeout, and at most2GB new outputs per arm. Preserve an interrupted arm without reporting it complete or restarting it for a more favorable result. Initialization, generator work, audit and total wall time are reported separately. The uniform-random smoke does not predict co-access fitting runtime.

## Exact proposal sources

Use a deterministic cycle of four sources, four bundles of each per pool. Random draws use one documented std::mt19937_64 stream per arm, never reseeded. The driver logs source-specific generated/duplicate/no-op/locked/scored counts. The same generator code runs in every arm; state-dependent proposals can differ across arms and are not claimed identical.

1. **Training co-access:** draw a training query uniformly, then two positions uniformly from its fixed1024 IDs. These are x/y; a/b are their current logical pages.
2. **Base geometric order:** draw x uniformly from all10M records. Using the unchanged base-PCA map and its original page membership, choose either adjacent original geometric page with equal probability (clamp at endpoints), and draw y uniformly from its five records. If x/y have different original IVF labels, instead draw y uniformly from the records on x's original geometric page having x's label. This bounded fallback always includes x and may yield a no-op; original tail pages can mix labels, so drawing from the entire page would not guarantee this source's same-list rule. a/b are the current logical pages of x/y. This is a declared cheap ordering proxy, not an exact nearest-neighbor list. It reads no query validation data.
3. **Training critical bank:** draw a training query uniformly. Pick its lowest-ID maximum-load bank and lowest-ID minimum-load bank from current counts. Select x uniformly among that query's IDs currently on the maximum-load bank, using a bounded scan of its1024 candidates. Pick a physical page uniformly among the slots belonging to the minimum-load bank; its inverse physical mapping gives b. Draw y uniformly from b's current five members; a is x's current logical page. The same component moves are available to C; J receives no extra bank oracle. Charge scans and inverse-map maintenance in generator time.
4. **Uniform:** draw x/y uniformly among all records, set a to x's current logical page and draw b uniformly among all logical pages.

Construct record-only, page-only and compound components from these bundles. Canonicalize unordered exchange endpoints and deduplicate identical moves. A same-page record exchange or same-bank whole-page exchange has no effect on this cold-service objective; omit that component. The latter is resource-equivalent, not a literal physical-address no-op. When one component is omitted, canonicalize the compound to its remaining component rather than giving J a duplicate trial. Recheck legality and resource equivalence at each scored step. Original page membership and IVF labels used for geometric proposals are immutable; bind their exact file and content hashes before fitting. If the verified auxiliary arrays are absent or inconsistent, stop rather than substitute another proposal source.

## Budget and rollback enforcement

Before scoring a step, determine the deduplicated affected-query count of every legal candidate without mutating state. This preprocessing is timed and charged to the driver. Reserve the entire pool's score work, the maximum possible selected move's commit plus inverse, and all outstanding suffix rollback debt. Do not partially score a pool when its complete work cannot fit. Reserve evaluator-call counts in parallel, including undo calls. Confirm predicted counts against the actual evaluator results.

Commit the best resulting global lexicographic score, even when worse than the current state. Stable ties use move type then canonical original record/logical-page IDs. Keep the empty prefix and best global prefix, and undo its suffix in reverse order. Independent record-ID and bank-page locks must permit a coordinate record move followed by its associated bank move. No score-based rejection may replace the prescribed best-prefix search. No score-selected restart, checkpoint or seed is exported.

## Required driver tests and audit

Before full fitting, remotely test: a coordinate record-then-bank sequence reaches the same state/score as its compound; best-prefix selection retains an earlier state after a harmful suffix; negative intermediate moves are actually permitted; operation-specific locks do not prevent that sequence; exact trial/commit/undo budget reservation holds at small boundary budgets; every source emits valid moves; deterministic reruns reproduce moves and final state; and exported maps are full capacity-preserving physical maps. These are tests of control semantics in addition to the already passed delta tests.

An independent auditor then checks all input/source/config hashes, the final map, objective via full recomputation, counters/limits, retained-move coverage and unchanged candidate identities. Report unique moved records/pages and represented training-query coverage, not merely the number of proposals. Low coverage is a limit of this finite experiment, not a proof that a method cannot work.

Only after each output is frozen may the existing exposed development test receive unchanged event-model replay. All three arms and existing references remain visible; the7,952 reserved queries remain sealed until a subsequent system/generalization freeze. A proxy improvement alone is not a service, end-to-end or novelty result.
