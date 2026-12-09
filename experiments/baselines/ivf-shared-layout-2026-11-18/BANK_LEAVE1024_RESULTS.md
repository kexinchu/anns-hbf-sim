# Ordinary bank-map generalization diagnostic

The single frozen run and independent audit completed on cloudsys01. Starting from query-free base-PCA page groups, the unchanged mapper used 31,744 of the existing 32,768 GPU training queries. Seed 20261123 chose 1,024 excluded queries; seed 20261124 chose a fixed 1,024-query reference subset from fitting queries. Neither seed was selected from results. The map froze before evaluation.

| Cohort | Stripe service μs | Trained service μs | Within-cohort saving | Relative saving |
|---|---:|---:|---:|---:|
| Same-source excluded 1,024 | 21.421000 | 20.592656 | 0.828344 | 3.8670% |
| Fitting-data reference 1,024 | 21.558760 | 11.831844 | 9.726917 | 45.1182% |
| Previously exposed public 1,024 | 21.385208 | 20.449698 | 0.935510 | 4.3746% |

The descriptive paired normal intervals for saved service time are [0.620030, 1.036657], [9.507721, 9.946112], and [0.737529, 1.133492] μs respectively. The fitting-data reference is not independent evaluation. The public cohort was already exposed; this diagnostic does not consume or qualify the 7,952 reserved queries.

All 10 million records retain their original page grouping, every page has five records, the physical page mapping is an exact permutation, touched-bank slot quotas are unchanged, and untouched slots remain fixed. Within each cohort the page count is identical before and after mapping. Independent reconstruction verifies row/query-ID exclusion, both seeded memberships, trace contents, source/input hashes, and candidate-order request hashes.

The large fitting-data gain mostly fails to transfer even to queries from the same training source. This weakens a public-domain-shift-only explanation. It does not establish the cause of the gap or show that additional representative training data cannot help. The approximately 4% ordinary bank-mapping gain is real within this model, but is already an ordinary baseline, not evidence of a new HBF mechanism.

A next useful comparison would test a predeclared generalization control or learning objective against this existing mapper, using the same isolated queries and resource constraints. Repeating finite-cohort optimization without addressing this gap would be less discriminating. No new fit or selection is implied by this recommendation.

These are cold all-ready full-page HBF model replays, not measured E2E. Evidence: `bank_leave1024_independent_summary.json`; raw traces and six per-query replays remain remotely in `t2i/bank_leave1024_v1/independent_audit/`. No local numerical experiment ran.
