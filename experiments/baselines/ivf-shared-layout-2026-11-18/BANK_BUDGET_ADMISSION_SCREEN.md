# Bank-budget candidate admission: finite idea screen

Verdict: not a new direction commitment or demonstrated mechanism. Relaxing the candidate set at a fixed recall target is legitimate, but “skip weak candidates on busy banks” currently combines standard accuracy-adaptive search with cost-aware admission. No real trace yet shows a residual beyond that strongest compatible composition. Do not prototype or claim novelty from this screen.

## Primary prior and what it covers

[Learned Adaptive Early Termination, SIGMOD 2020](https://www.pdl.cmu.edu/PDL-FTP/BigLearning/mod0246-liA.pdf) uses intermediate search information to predict query-specific termination, comparing adaptive search with fixed configurations at the same accuracy. Therefore replacing uniform global R with a query-dependent budget is already a baseline requirement, not a new mechanism.

[SPANN, NeurIPS 2021](https://www.microsoft.com/en-us/research/wp-content/uploads/2021/11/SPANN_finalversion1.pdf) applies query-aware pruning to posting lists. [RaBitQ-SSD](https://github.com/VectorDB-NTU/RaBitQ-SSD/blob/main/README.md) uses distance bounds for individual candidate pruning and coordinates page reads asynchronously. These cover confidence-guided work reduction and finer I/O admission; neither cited description establishes this exact per-HBF-bank policy.

[LAANN §4.2–4.3](https://arxiv.org/html/2606.02784v1) changes graph-search work according to query phase and memory residency, prioritizes work relevant to subsequent I/O decisions, and reranks during I/O waits. It is not an IVF bank-budget algorithm, but invalidates a broad claim that relevance-aware I/O/computation admission is new.

[FusionANNS](https://www.usenix.org/system/files/fast25-tian-bing.pdf) supplies the compatible centroid-bucket layout, page deduplication and buffered reuse; [Starling](https://arxiv.org/html/2401.02116v1) exploits additional useful vectors in fetched blocks. Both must remain available to a candidate-priority baseline. The focused search did not identify a primary paper proving an identical per-bank IVF algorithm; absence in this screen is not novelty evidence. Generic deadline/cost-aware scheduling is a comparator design principle here, not an unsupported claim that a specific cited ANN system implements it.

## What changes, and what does not

With fixed layout and immutable ADC, a scalar global R selects a prefix. Bank-dependent thresholds can choose a non-prefix set: a slightly weaker candidate on an idle bank may be cheaper than a stronger one whose page extends the critical bank's service. Thus this policy is not algebraically identical to scalar adaptive R. However, ordinary page-utility divided by incremental service cost, or admission under a deadline, already expresses the same choice. Adding the word bank does not establish a new mechanism.

Incremental cost must be evaluated after page coalescing and already-issued work. Several candidates may share one paid page; a crossing record may require a second page. Per-bank quotas alone ignore shared channel/link contention. With enough independent work, dropping a page off the critical path might save no completion time. Bank mapping must first be balanced using the same training-only budget and capacity; query-specific remapping is not free.

The observed R10k versus R20k fraction-at-least-0.9 values near .897/.901 are an aggregate operating-point comparison, not a license to drop arbitrary candidates. They do not identify which omitted records are safe or establish a statistical margin above the joint quality gate. Mean recall, the per-query success fraction and original-ID exact-distance ties remain the declared quality contract. No thresholds may be selected from confirmation queries.

## Minimum real evidence before any promotion

Use one existing validation workload, fixed qualified representation and actual native ADC/addresses. Preserve a contiguous global-R baseline, an adaptive confidence/early-stop baseline, and page-priority admission with coalescing, opportunistic complete-record scoring, base geometry and matched bank placement. Compare all at the same predeclared recall and total memory, with GPU ranking/control and raw scoring charged. A ground-truth-aware admission oracle is only a diagnostic ceiling.

The necessary counterexample is a measured/modelled query where the bank that determines completion carries low-value marginal pages, useful alternatives exist on noncritical resources, and a rule using only available scores/history identifies them without losing the quality gate. Show the exact skipped pages, marginal service change, returned top-k, and why ordinary adaptive-R plus cost-aware page priority cannot realize the same choice. If the proposed rule is simply that priority policy, it is the strong baseline rather than a new design.

A win in raw service alone is insufficient: producer selection currently contributes substantial cost, and an admission pass can consume the saving. Population qualification needs an independent test after validation freeze; the thin current point gates do not support a deployment guarantee. Without that concrete distinction and evidence, reject the mechanism claim while retaining the observation that quality and bank-critical service can be jointly measured.

No experiment, new candidate fit, layout rewrite or GPU prototype was performed for this screen.
