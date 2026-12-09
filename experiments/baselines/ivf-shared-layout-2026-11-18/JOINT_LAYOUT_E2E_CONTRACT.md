# Joint layout: deployment and end-to-end evidence contract

Status: evaluation contract, not an executed system or a positive design claim. The previous goal turn made progress by completing the matched optimizer experiment and independent audit. The resumed goal remains active and requires a generalizing system design against strong compatible combinations.

## Separate the two evidence roles

T2I10M supplies frozen full-training traces, established geometry/SET baselines, and a reserved independent query cohort. It is suitable for layout learning and generalization experiments. The existing native producer profile reports an A6000-class device with 50,896,568,320 CUDA bytes, so this 8GB raw corpus does not itself establish a capacity-driven HBF deployment. Its native p256/R1024 batch1 producer measurement is approximately 866.8us, whereas the current cold modeled raw service is approximately 20.4us. These are separate component measurements; do not add independently selected medians and call the sum measured end-to-end latency.

Actual BIGANN1B on kexin-server supplies the separately verified constrained-memory deployment. Its 8GB code configuration nearly fills the available GPU memory. A general cross-cell vector-to-page map cannot be treated as free, nor may the within-cell implicit descriptor implementation be reused without modification for arbitrary regrouping. The T2I layout result alone says nothing about this workload's quality or physical service.

## Freeze the comparison before new confirmation

Use the existing training traces to construct layouts and the already exposed validation/test cohorts for development only. Keep the 7,952-query confirmation file unopened by candidate generation and evaluation until the algorithm, comparison set, runtime contract and quality gate are frozen. Its preparation and content-disjointness audit are recorded in T2I_UNSEEN_COHORT_AUDIT.md. Prior creation of a file is not a proof that no other process ever read it.

Comparators include unchanged base-PCA plus train-only bank placement, published SET adaptation plus the same placement, and a shared-objective ordinary alternating/FM-style refinement. A joint candidate must share its training data, initial state, proposal information and feasible address representation with the latter. Count touched-query updates and objective evaluations in addition to elapsed construction time; one compound proposal is not equal work to one coordinate proposal. Report the initial layout even if all refinements regress.

The current full-page resource-bound score is a search surrogate. Independent replay must retain the existing protocol, request order, physical bank/channel mapping, buffers and credits. Do not call optimization of the bound an optimization of measured latency.

## Charge an executable representation

For an unrestricted research map, explicitly store and charge vector-to-page and within-page slot information, or demonstrate a code/raw rewrite that eliminates it. At 10M vectors a 32-bit page map alone occupies 40MB; that is not the entire serving representation. The original-ID mapping and final tie rule also remain necessary.

For a constrained deployment candidate, within-IVF-list code/raw co-ordering may make record addressing implicit. A bijection of pages inside a list extent can use a small parameterized rule, but its restricted placement space must apply equally to candidate and comparators. Check actual tails, records crossing pages/sectors, file extents, uniqueness and physical bank quotas. Do not translate the T2I five 800-byte records per page into the BIGANN 132-byte record format without deriving its layout separately.

Allocate metadata and raw-output storage before sizing the producer arena. Preserve the observed full-versus-tiled dispatch decision and count any producer slowdown induced by extra layout metadata. Rebuilding/reordering raw data and codes, fitting cost, and updates under query drift are system costs, not free preprocessing if the proposed deployment relies on frequent adaptation.

## Completion timeline and permissible claims

The intended query timeline begins with the input query and includes coarse routing, native PQ evaluation/selection, physical descriptor production, request admission, physical response availability, finite receiver/storage occupancy, exact raw scoring and final top-k. Preserve stream dependencies and the original-ID tie contract. An address-only descriptor benchmark or raw fixture uploaded before the timer does not cover this timeline.

Without an HBF device, a composition containing an HBF event model must be called a modeled or hybrid end-to-end estimate. Measured GPU stages should bind to the same query, candidate order and representation; modeled response readiness must feed the consumer dependency rather than being added as an unrelated phase median. Report queueing/overlap assumptions and separate GPU measurements from HBF assumptions. NVMe or delayed host copies cannot silently stand in for physical HBF behavior.

For a system claim, compare the complete feasible pipeline at matched quality and memory budget, including the strongest compatible producer and response protocol. Check mean and tail latency, throughput/batching wait, bytes, commands, senses and busiest-bank work. If layout saves raw-service time but leaves end-to-end benefit unverified or negligible, retain it as mechanism evidence and continue investigating the system; do not mark the goal achieved.

## Authoritative current evidence

- MATCHED_OPTIMIZER_CONTROL_RESULTS.md: completed finite-cohort grouping attribution and independent replay.
- ORDINARY_JOINT_LAYOUT_BASELINE_MATRIX.md: compatible ordinary controls and SET page-label invariance.
- JOINT_GROUP_BANK_MECHANISM_REVIEW.md: closest primary prior work and the shared-objective comparison requirement.
- gpu_t2i_test_p256_r1024_profile.json: native producer scope and CUDA memory report.
- CURRENT_RUN.md: remote run status and actual1B component evidence; superseded status text is historical.

No statement here establishes novelty, unseen-query speedup, measured HBF behavior or a completed OSDI-quality design.
