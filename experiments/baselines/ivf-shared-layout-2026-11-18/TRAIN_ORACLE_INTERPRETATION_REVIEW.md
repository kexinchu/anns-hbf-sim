# Independent interpretation review

Reviewed `TRAIN_ORACLE_OPTIMIZER_CONTROL_PROTOCOL.md`, `ORACLE_COHORT_COVERAGE_SCOPE.md`, `oracle_cohort_coverage_v1.json` and the completed `matched_optimizer_control_v1_summary.json`. This is a text-only review: no fitting, simulation or numerical execution by this reviewer. The completed page-count summary supersedes the protocol's older “authorization required / unexecuted” status. The parent reports secondary latency evaluation is underway; no secondary result is incorporated here.

**Verdict:** the two-arm control can identify an empirical advantage of fitting a particular cohort under a fixed optimizer budget. It cannot identify a population oracle or isolate the value of future knowledge from exposure and query-source differences.

| Evidence | Supported interpretation | Unsupported inference |
|---|---|---|
| Full train sees 94.77% of test incidences | Almost all test candidate occurrences involve vectors observed in full training; wholesale vector non-exposure cannot explain the full-training learner's behavior. | Their co-access partners, useful page groups or latency-critical bank loads were seen or predictable. |
| Test singleton incidences are 76.66% | Many records impose only one query's demand in this finite fitting objective; query-specific packing is a plausible source of in-cohort gains. | Those records are rare in the population, or the witness will necessarily fail to transfer. |
| Matched train1024 sees only 22.76% of test incidences | Equalizing cohort size substantially lowers direct exposure; the T-versus-O comparison has a large exposure asymmetry. | This control tests whether the fully exposed train32768 learner can recover the oracle gap. |
| Train1024 singleton incidences are 78.01% | Sparse incidence structure is also present in the equal-sized training objective. | Test singleton abundance alone proves a special test distribution or uniquely easy oracle problem. |

General interpretation rules, fixed before viewing the results:

- If T improves the existing test cohort relative to the unchanged base, it supports transfer of training-derived page refinement for these fixed candidate traces. Since the test cohort has already informed the research process, this is a controlled transfer diagnostic, not fresh qualification. It does not by itself separate geometry, marginal popularity and co-occurrence as the causal signal.
- If T closes much of the historical learner/oracle gap, optimizer, initialization and cohort-size differences were material confounds **as a bundle**. These two arms do not separately identify which historical difference mattered.
- If O improves its fitting cohort much more than T improves that cohort, call this a finite-cohort fitting advantage under this proposal schedule and budget. Low T exposure, learn-versus-public query-source shift, and cohort-specific combinations remain alternative explanations. Do not call the gap irreducible foresight or an amount another learner can necessarily recover.
- If O has a large fitting gain but T does not transfer, that does not establish that structural/co-occurrence generalization is impossible. Conversely, an O fitting gain alone supplies no positive evidence for generalization.
- Two million identical proposals equalize algorithmic effort, not optimization convergence or achieved optimality. Accepted counts and objective traces help describe the outcome, but cannot certify either optimum. A feasible O layout upper-bounds minimum cost on that finite cohort; its achieved savings are a lower bound on achievable savings there, not an upper bound on all possible improvement.

The inherited training-only bank map may incorporate the full training cohort. Thus T has 1024-query **page-refinement exposure**, not necessarily only 1024 queries of total system training. Keep that common map fixed and disclosed. Page-count improvements must be reported separately from modeled latency: page swaps can change critical-bank load even with an unchanged physical bank map. None of these results is a physical HBF or end-to-end latency measurement.

## Completed page-count result review

The archived summary marks both arms complete and binds manifest SHA `3c93718289acae8146460a81ed862ae2b28928a3a7618bba8dd0c49a0238249f` and page-count artifact SHA `1fbd9a93142db37f3332bda854025b46d83eabc0e6b843a2400ce7b9d14f511d`. This review reads its aggregate values; it does not independently rerun the optimizer or recompute hashes. T accepted 265,957 proposals and O accepted 258,088 within their common two-million-proposal budget.

| Frozen layout | Train1024 mean pages | Test1024 mean pages |
|---|---:|---:|
| Initial shared base | 760.283 | 749.151 |
| T: fitted to train1024 | 497.964 | 773.807 |
| O: fitted to test1024 | 783.427 | 494.158 |

Both arms strongly improve their own fitting cohort and worsen the other cohort relative to the same initial layout. This reciprocal pattern supports **cohort specialization under the fixed empirical objective and optimizer**, rather than a story in which only the public test cohort is unusually easy to fit. T's test transfer is negative: 24.655 extra pages/query, with the archived paired normal 95% interval [23.557, 25.753]; 999 queries worsen, 18 improve and seven tie. O saves 254.993 pages/query on its fitting test cohort, interval [249.511, 260.475], with all 1024 improving. These intervals are the summary's descriptive query-level intervals. In particular, O's interval is not a held-out generalization interval: those same queries selected its layout, and shared-layout fitting couples their outcomes.

The similar in-cohort gains and reciprocal transfer losses are consistent with sparse-cohort packing that rearranges records useful to the fit cohort at the expense of other combinations. They do not prove that sparsity is the sole cause. Both cross-evaluations also cross learn/public source distributions; reversing the direction does not remove that confound. This result therefore cannot separate finite-sample specialization from source-distribution effects, nor establish that no within-source shared structure is learnable.

The controlled optimizer fails to produce a useful transferred improvement in T. Thus “using the exact oracle optimizer on this fixed train1024 subset closes the gap” is directly rejected. What remains unresolved is whether a larger training cohort with much greater vector exposure, a different objective or stronger statistical generalization can recover useful benefits. No additional run or changed optimizer is justified by silently promoting those possibilities into findings. The observed T-to-O test difference also combines T's degradation with O's gain: report the base-to-O gain separately rather than treating the full T-to-O gap as available improvement over the existing base.

No latency conclusion follows yet. Retain the page-count result even if the pending fixed-bank service model changes the ranking or effect size. The single proposed transfer experiment below remains the appropriate discriminator; no new experiment was executed by this review.

**At most one necessary follow-up, proposed only:** freeze the completed O, T and unchanged base layouts, then evaluate all three once on one newly reserved, content-disjoint 1024-query cohort from the same public-query source as O, using the identical candidate producer and resource contract. Fix membership before examining results; make no swaps, bank refits, parameter changes or variant selection. Report paired page-count and modeled-service changes versus base, alongside O's existing fitting-cohort gain and marginal vector exposure on the new cohort. This single transfer test asks whether O's finite-cohort advantage survives new queries without the learn-versus-public source mismatch on O's fit/evaluation boundary. Retained benefit supports within-source transfer of the frozen shared layout; collapse supports specialization of this witness. Neither outcome certifies a population optimum or uniquely attributes transfer to co-occurrence rather than geometry/popularity. If genuinely untouched same-source queries are unavailable, report that qualification as unavailable instead of relabeling reused test rows as independent.

No additional optimizer run, baseline implementation or tuning is recommended by this review.
