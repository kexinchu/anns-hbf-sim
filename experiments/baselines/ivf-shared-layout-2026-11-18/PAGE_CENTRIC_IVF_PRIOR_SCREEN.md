# Page-centric IVF: finite prior and mechanism screen

Verdict: do not promote page-min selection or scoring already fetched page contents as a new HBF mechanism. There is a credible producer implementation control—fuse ADC with per-page reduction before production top-P—but no demonstrated residual beyond ordinary grouping, coalescing and block search. No GPU experiment was run for this screen.

## Closest primary work

- [FusionANNS, FAST 2025, §3.4](https://www.usenix.org/system/files/fast25-tian-bing.pdf): centroid-associated raw-vector buckets, packing bucket tails, vector-to-page mapping, within-mini-batch I/O deduplication and reuse of DRAM-buffered pages across mini-batches. Its described reranking requests are vector driven; the inspected text does not establish fused GPU page-min top-P selection. This distinction is an implementation opportunity, not evidence of novelty.
- [Starling, §5.1](https://arxiv.org/html/2401.02116v1): block search computes distances for the contents of a fetched block, exploits useful additional vertices, uses PQ for routing, and pipelines I/O with computation. It explicitly treats extra computation as a cost. Although its traversal is graph based, consuming useful data from a paid block is already covered and is compatible with an IVF reranking baseline.
- [SPANN, NeurIPS 2021](https://www.microsoft.com/en-us/research/wp-content/uploads/2021/11/SPANN_finalversion1.pdf): balanced small posting lists, boundary-vector replication, and query-aware list pruning. Its centroid-based list selection differs from per-vector ADC page minima. Replication and altered partitioning must be charged rather than treated as an equivalent free layout.
- [RaBitQ-SSD authors' implementation](https://github.com/VectorDB-NTU/RaBitQ-SSD/blob/main/README.md): memory-resident partial codes prune individual candidates and an asynchronous pipeline coordinates page reads with computation; raw-vector exact reranking is supported. Changing quantization, page requests and overlap is therefore also a strong compatible control, not by itself a new HBF contribution.

This is a focused primary-source screen, not proof that no prior implementation of grouped page selection exists.

## Equivalence and actual residual

Fix routed candidates, layout and a total ADC order `(score, input_position)`. For a record-to-page incidence relation, give each page the smallest key of any incident candidate. Sorting these minima yields the same first-occurrence page order as traversing globally sorted candidates and emitting each page once. Pages sharing a crossing record require a consistent page tie rule. This is a mathematical inference, not a claim made by the cited papers.

Consequently, a page budget P changes the stopping rule relative to fixed vector R; it does not inherently create better page priorities than vector order followed by deduplication. The strongest semantic comparator stops after the same P distinct pages and scores the same legally available complete records. At that contract, layout, pages, raw work and results can be identical. The remaining difference is implementation: materializing/selecting N vector scores versus fused segmented minima and selecting among pages. Ordinary segmented reduction plus an established selection library is the relevant baseline.

Top-few scores, sums or estimated utility per page can change page order, but become new approximate retrieval policies. They require frozen validation, independent held-out quality, equal storage and a comparison to the minimum-score page baseline. There is no current evidence justifying such a branch.

## Costs that cannot disappear

All routed codes still need ADC unless a separate justified pruning rule is introduced. Charge reduction, page IDs/keys, tie handling, selection workspace and actual corpus residency. With 132-byte records and 4096-byte pages, records cross boundaries: a fetched page does not provide every intersecting record in full. Either restrict scoring to records whose complete bytes are available or charge missing partner pages. Do not substitute a fictitious fixed 31-record page layout. A rewritten aligned layout needs new padding/capacity accounting and co-reordered codes/raw records.

Full-page output already paid by the chosen model can support extra raw scoring, but GPU raw arithmetic, gathering, duplicate suppression, staging lifetime and final selection are still costs. A partial-output baseline must also charge additional bytes. Original-ID exact-distance ties remain the final result contract.

## Falsifiable implementation control, not a proposed paper

The only concrete finite discriminator is a matched-query comparison of (A) strongest production vector selection plus coalescing and scoring all complete fetched records, (B) fused ADC/page-min plus production top-P with precisely the same page/output semantics, and (C) the same grouped implementation under ordinary SSD-style block search assumptions. Match recall and real GPU memory; include raw completion and boundary-page costs. If B improves only generic selection state, record that engineering result without attributing it to bank cache hits or claiming an uncovered HBF mechanism. There is presently no trace showing a benefit that C cannot explain.

Independent discussion with the bounded-selection agent reached the same equivalence and boundary-record conclusions. No heavy build, new layout, quality tuning or GPU run was authorized or performed by this screen.
