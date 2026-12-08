# What the 90.20% / 73.93% rule actually uses

Frozen model: v22 plus_partial_rank, depth4, min_samples_leaf200. Train queries0..3999, calibrate4000..4999, validate5000..9999. Threshold0.4967313479298537 was chosen on calibration to achieve aggregate precision>=90% with >=200 selections; it is not a requirement that each individual probability exceed90%.

Actual splitting features:

| Feature | Definition at the completed score batch | Tree importance |
|---|---|---:|
| batch_rank | Node's exact inner-product score rank among all newly scored nodes in this batch; score descending, node ID breaks ties |84.50%|
| remaining_pages | Number of this wave's already-known mandatory pages whose scoring has not completed |7.35%|
| prefix_unexpanded_rank | Rank among unexpanded nodes retained in the partial beam built from old committed frontier plus completed score batches |3.64%|
| wave_batch_count | ceil(total already-known mandatory pages /1024), not future actual pressure-flush job count |2.66%|
| completed_fraction | Mandatory pages scored so far / total mandatory pages already known for the wave |1.85%|

Importance is the tree's split-impurity statistic, not causal attribution or fraction of latency saved.

Candidate population: newly scored nodes in the partial beam's first64 unexpanded entries. Only nonfinal batches after the first two logical waves; exclude sources with no unseen, non-current-wave neighbor page. The original model used beam128; quality-qualified replay uses beam256 and recomputes transferred coverage without retraining.

Other offered features had zero importance: absolute exact IP, score gaps to oldtop10/64, rank against old frontier, same-page best-score gap, same-page occupancy in partial beam, count of old unexpanded entries. Supplemental outgoing-neighbor state counts and incoming-parent support did not improve validation selections. There is no future exact distance, final beam rank, future expansion order or future read time among the inputs.

Example: a node with very high batch rank and a good current partial-frontier rank tends to survive additional competing scores. A weaker-ranked node becomes more credible when few demand pages remain to be scored. This predicts next-wave expansion; it does not certify that every neighbor-page prefetch will finish early or remove a critical wait.

Original held-out result after requiring at least one novel neighbor page: precision90.1978%, coverage73.9259% of all fresh next-expanded nodes. The approximately20.65% number belongs to fixed partialtop8, not this tree.
