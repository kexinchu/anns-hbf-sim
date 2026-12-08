# Finite-cohort oracle coverage audit

Status: coverage calculation completed on restored cloudsys01 access. Results appear below; exact-optimizer layout fitting remains unexecuted. No local numerical execution was used.

Existing archived SET metadata already reports T2I training coverage of 73.985% from 32768 queries and 33,554,432 incidences (`HYPERPAGE_ADAPTATION.md`). The completed audit adds the missing test-frequency, train/test-overlap and size-matched information; training coverage was not wholly unknown.

`coverage_oracle_cohort.py` reads existing candidate IDs only, verifies no duplicate IDs within each query, records source/input hashes and emits unique-vector counts, query-occurrence histograms and singleton-incidence fractions. It compares GPU batch128 train32768 and GPU batch128 test1024 only after their manifests are verified. It also reports a deterministic seed20261122 1024-row training subset, solely as a cohort-size control. A separate CPU oracle-test trace receives standalone statistics; it is not mixed into GPU train/test overlap.

What these statistics can discriminate:

- Many test-cohort singleton vectors and low corpus coverage would make packing specific known queries without accounting for most future queries a plausible contributor to the witness gap.
- Low test-target coverage by the full training set would identify limited direct exposure to those records, rather than prove that their geometry is unlearnable.
- High vector exposure with poor learned performance would rule out the simplest explanation that almost all test records were never observed. It would not establish that the relevant co-access pairs, higher-order groups or bank loads were observed.
- Comparing the full training set with a fixed 1024-query subset separates some finite-cohort-size effects. It does not make different query sources/distributions identical: T2I training uses the learn-query source and testing uses held-out public queries.

What coverage cannot establish:

Marginal counts do not show whether one legal shared page layout can satisfy competing query groups, whether the witness survives new queries, whether a learner can predict useful co-access, or whether a page-count gain improves critical-bank time. No histogram proves that the finite-test optimum equals an unknown-population optimum. Even perfect training coverage of every test vector leaves query-specific combinations unknown.

An actual generalization assessment would freeze a layout fitted to one cohort and evaluate it on an independent cohort under the same candidate producer, quality and resource contract. Comparing equal-sized training cohorts or learning curves would require separately authorized layout fitting; it is not part of this light audit. A held-out evaluation of an existing witness could measure its transfer, but it would still not certify a population optimum. Current reported oracle bounds remain empirical-test-cohort bounds regardless of the coverage outcome.

## Exact-optimizer attribution control, source assessment only

The existing SET adapter calls the published `refine_layout('SET', ...)` with empty IVF graph adjacency, fixed capacity, initial recursive geometry, at most eight passes and ordinary/freeze-uncovered variants. It is a capacity-preserving refinement of query-set page connectivity. The oracle script also minimizes empirical query-page incidences, but uses a different query-sampled pair/victim proposal and strict-improvement swaps for a fixed proposal budget. Thus SET controls the abstract objective and a strong published optimizer; it does not hold the exact optimizer, proposal budget, cohort size or initial layout constant.

A finite matched control would apply the identical frozen `shared_oracle_swaps` algorithm, seed, proposal budget and capacity to (a) a fixed 1024-query training subset and (b) the 1024-query oracle test cohort, starting both from the same base-PCA map. Evaluate the unchanged outputs without selecting variants. Initially compare page count and the same fixed bank mapping; otherwise independently fitted test-aware banks introduce another attribution factor. Existing W starts from a different layout, so it cannot substitute for arm (b) in a matched-initial comparison.

That control would clarify optimizer/budget versus cohort information; it still would not isolate pure foreknowledge from source-distribution differences, since T2I training and testing query sources differ. A large remaining gap would be an empirical cohort-fit gap, not a certified irreducible or learnable population gap. No new fitting has been authorized or executed by this assessment.
## Completed matched-policy coverage (cloudsys CPU only)

After connectivity returned, `coverage_oracle_cohort.py` completed on cloudsys01 using verified native GPU batch128 IVF4096/PQ40, IP, nprobe256/R1024 train and test traces. The shared index SHA is `ba2151335a307fb3db6c64b323b8f0f6671d00bf202219037e8bffbe38fd3e00`. No layout fitting or new queries were used. Aggregate: `oracle_cohort_coverage_v1.json`, including full frequency histograms, input/source hashes and the deterministic subset membership hash.

| Cohort | Queries | Unique vectors | Fraction of incidences belonging to cohort-singleton vectors |
|---|---:|---:|---:|
| Full training | 32,768 | 7,398,497 | 0.05715299 |
| Existing test | 1,024 | 914,692 | 0.76659298 |
| Fixed training subset | 1,024 | 922,126 | 0.78013134 |

The full training cohort covers 0.94770718 of test candidate incidences and 0.94148303 of test unique vectors. The seed20261122 size-matched training subset covers 0.22762775 and 0.20392766 respectively. The standalone CPU oracle test cohort has the same aggregate unique/singleton statistics, but this calculation does not establish candidate-set identity and does not mix CPU candidates into GPU overlap estimates.

These observations support a sparse finite-cohort specialization interpretation: the oracle's 1024-query objective touches much less of the corpus and has many singleton incidences compared with the 32k training objective. However, most test candidate vectors were already observed in full training. Their presence does not reveal the correct future co-access partners, and these marginal counts neither prove irreducible future knowledge nor show that another training layout can recover the gap. The equal-size optimizer control remains unexecuted and needs separate authorization.

