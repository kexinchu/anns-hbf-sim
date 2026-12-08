# Page-centric IVF: finite conceptual screen

**Finding:** there is a plausible standard implementation opportunity to reduce selection state, but no demonstrated residual beyond the strongest compatible composition. Page-min is not a new candidate policy when compared against vector ranking with page-budget stopping, coalescing and exact scoring of every complete record in fetched payload. No prototype, GPU context or new query evaluation was launched for this screen.

## What is actually different?

Assign every physical page the minimum lexicographic `(ADC score, routed input position)` key of the records touching it. Breaking equal page keys with a fixed page ID order gives exactly the order of first page appearances when vectors are traversed in that same score order and their touched pages are emitted. This follows directly from the minimum definition. It holds for overlapping two-page records if both implementations use the same expansion and eligibility rules.

Therefore, at the physical-page count P produced by a fixed vector-topR trace, direct page-min/topP reproduces that coalesced page set, subject to identical threshold tie handling. Scoring every complete record from those pages can improve candidate coverage, but the vector/coalescing baseline can do the identical work on the identical payload. At a different P, page-min corresponds to an adaptive vector-rank stopping point; comparing only against a fixed R would omit this strong baseline.

Direct page aggregation can nevertheless save implementation work. It avoids retaining and selecting all N vector scores when only approximately N/31 page scores are needed, and can fuse the local minimum with ADC. This could reduce selection workspace and primitive cost in the measured producer. It is ordinary segmented reduction plus top-k, not an HBF-specific mechanism or an intrinsic lower-bound violation. Both approaches still evaluate the resident codes unless a separately justified pruning rule avoids that work. Measured custom/cuVS costs do not prove the best achievable grouped-selection cost.

Top-few scores, sums, or votes per page can change page order and thus the quality/I/O tradeoff. That is a new policy requiring validation; it is not covered by the page-min equivalence proof. There is currently no replayed qualifying trace showing that it beats a tuned page-budget min/coalescing baseline at equal resources. Naming it page-centric does not establish novelty over bucket or block search.

## Physical and execution contract

- Records are132 bytes including original ID;31 records occupy4092 bytes, not a universally aligned page. A crossing vector requires both pages before exact scoring. Pages must not receive free partner reads, free complete-vector reconstruction, or padding interpreted as records.
- The existing original-IMI code files already follow each raw cell's record order, so a current-layout page-min aggregation can derive ownership from cell start, local rank and132-byte stride. Geometry permutations require physically co-reordering code and raw files to retain that cheap implicit relation. An offline inverse map from the partial structural diagnostic is not a deployable free4GB resident map.
- Whole-page exact scoring means more128-dimensional distances than scoring only R selected records. Include that compute, page staging, boundary carry state, top10 merging and control overhead. Existing full-page HBF transfer accounting does not make the extra computation free.
- Process pages in bounded batches if full payload does not fit beside8GB codes. Charge actual buffers and any interference with the resident producer. No near-bank arithmetic is assumed unless granted to both baselines.
- Existing geometry coverage is partial:4,893 cells/30,443,344 vectors over16 validation queries. It supports a virtual layout diagnostic, not a completed132GB rewrite or held-out generalization.

## Smallest discriminating check, if root elects to pursue it

Use existing q1793/q111 canonical6B full-score artifacts and qualifiedR50k traces, not new queries. First derive exact page-min ordering and verify the equivalence above at each trace's original page count, including crossing records and ties. This is an implementation/contract check expected to show no semantic advantage.

Then, only if justified, compare frozen page-budget policies on the same ordered routes: min, one declared top-few aggregate, and vector ranking with page-budget stopping. All must exact-score the same definition of complete paid-payload records, use raw `(integer distance, original ID)` ties, charge complete page-pair reads, and report recall versus physical reads and extra exact-distance work. Page budgets and any aggregation parameter must be selected on validation and frozen before separate confirmation. A win from min aggregation alone establishes an ordinary stronger implementation baseline; a top-few win would establish a quality-policy observation, not yet an HBF-specific systems contribution.

The discriminating systems question is whether physical page aggregation plus bounded payload scoring leaves a same-query, same-resource cost that an ordinary grouped-selection/coalescing implementation cannot match. Existing artifacts do not supply such a counterexample. The current conclusion is **none demonstrated**, while retaining the grouped-selection optimization as an unmeasured strongest-baseline control rather than declaring the research problem exhausted.

Evidence inspected: `DESIGN_RESIDUAL_REVIEW.md`, `INDEPENDENT_SYSTEM_REVIEW.md`, `STRUCTURAL_LAYOUT_1B_CONTROL.md`, `CUVS_TIE_FAIRNESS_REVIEW.md`, and the canonical producer/raw-record source contracts. The baseline agent is independently checking primary-paper coverage; this note makes no new priority claim.
