# Independent report claim audit — BIGANN checkpoint

CPU/read-only review at 2026-11-20T02:34:40.305223+00:00.
Reviewed RESULTS.md SHA256: `3ee287074234428b890aa34d6f2fef907bc08feefaa364015d970e7ab10949c5`. Experiment sources and results were not modified. INT8 has not been reviewed at this checkpoint. T2I numerical claims and private-kernel naming/profiler interpretation belong to the other independent reviews; this checkpoint covers BIGANN reuse, bytes, timing cohorts and transfer boundaries.

Verified findings:

- Resident table values match independently rechecked raw graph samples: all896 rows128:1024, 3 repetitions per variant/B, 48 saved answer arrays, 43,008 query outputs exactly equal to original reference. Graph event scope includes layout/conversion, distance and complete top10. H2D/D2H, touch, metadata construction and arrival delay are outside.
- Calibration and confirmation do not overlap. Actual resident calibration uses rows0:B for each B, five repeated graph samples and minimum median among9 dedicated variants. These are inside first128, not all128 when B<128.
- ID reuse, required-page reuse and dense-union useful-pair percentages match the all1024-query shape statistics. They are redundant occurrence ratios, not pairwise intersection counts. The report correctly avoids simultaneous-inflight claims.
- Exact V128 content checks cover all1024 queries in8 B128 batches. Cross-query content redundancy after each query is deduplicated is0.1576413%; ID redundancy is0.1575879%. Additional union reduction by content instead of ID is0.0493457% of all candidate occurrences. Same-content/different-ID entries retain separate top10 identities; content sharing alone does not license dropping IDs.
- Required page bytes average42,214,756/query, full records2,640,000, vector-only2,560,000 and original-ID bytes80,000. The byte ledger actually unions cross-page132-byte intervals in separate file namespaces and finds no duplicate record-start/overlap; R*132 is verified here rather than assumed.
- Record/page occupancy6.253737% is ratio of summed record bytes to summed required4KiB page bytes, not mean per-query occupancy (which is6.610481%). Actual gap-inclusive SSD reads average80,026,848/query and are distinct from required page bytes.
- FixedR20000,D128 has no variable-length global-max API padding. Small dedicated tail-slot padding is not equivalent to performed distance arithmetic. Internal tile geometry and dense nonmember pairs remain different denominators; the report labels geometry as geometry, not measured utilization.
- The resident dedicated B128 mean is6.368380971 us/query. Using full-record2.64MB yields414.548064 decimal GB/s. This is a conditional candidate-consumption-stage crossover under same batching/representation and stable supply. The report explicitly excludes candidate generation/competition and end-to-end throughput, and does not equate SSD4KiB pages with HBF pages, sense units, bank mappings or external bus bytes.

Initial wording clarifications (resolved in subsequent read-back below):

1. Label the reuse/pair geometry table and required-page byte mean as statistics over **all1024 queries, including the first128 calibration partition**. The performance table separately covers896 held-out rows. Numeric byte numerator2.64MB is constant so its GPU crossover calculation remains valid; the full-cohort page distribution must not silently become a held-out-only distribution.
2. State resident calibration as **first B queries at row0, five graph samples, minimum median**. “Independent calibration batch” is consistent but does not alone expose the smaller B<128 tuning population.
3. Mark union6.593ms as **only the first confirmation B128 batch (rows128:256), five fixed-input graph replays, prebuilt unique metadata and no matched32MiB touch**. Dedicated0.815ms is the all896×3 touched mean. Both are measured, but their ratio is not a same-cohort/same-cache-control paired speedup. The report can describe the observed direction with this limit; rigorous paired ratios need existing matching first-batch controls or a matched new experiment.

No change to the stated HBF conclusion is required: current data does not establish a controller requirement or an unsolved overall-system residual. Low identical-content reuse does not rule out representation, cache-line, compression, partial-sharing or tile-level benefits; none is measured by this duplicate-occurrence statistic. Strongest measured variant is not global optimality.

## Read-back of corrected report

At 2026-11-20T02:35:04.362052+00:00, RESULTS.md SHA256 `11139d57dbacecc31cf2584242a23b7cd43f459faec58a38cde6569a58883a4e` explicitly resolves all three points above: all1024 statistical cohort, first-B calibration with5 rounds/median, and first-batch union graph scope. The report now compares union6.593ms with matching first-batch untampered-cache-control fuseddp2560.808ms; independently audited raw mean is0.8077312111854553ms. Both use rows128:256 and5 graph replays without extra32MiB touch. They are separate experiment executions, not simultaneous paired samples, but cohort and advertised graph-cache control now match.

No outstanding BIGANN report-scope correction at this checkpoint. INT8 evidence remains pending and must be audited separately before incorporation.

## INT8 v1 checkpoint

AUDIT_BIGANN_INT8.json/md now independently audit completed int8-main-v1 and int8-tracegraph-v1. Both pass source hashes, all8 shapes,3 repetition coverage and all16 archived rep0 answers against old reference. Remaining repetitions have runtime assertions rather than stored arrays. Tracegraph v1 does not apply32MiB touch on the full896 cohort; it cannot be inserted into a strictly cache-control-matched resident table. Matched v2 with per-batch touch and all-repetition output storage remains pending. No GPU work was performed by this reviewer.

## Final matched INT8 v2 checkpoint — complete

AUDIT_BIGANN_INT8_V2.json/md independently pass all24 stored answer files (21,504 query outputs), all8 shapes×3 repeats, explicit ascending offsets128:1024, output SHA and5 base/kernel/helper/wrapper SHA bindings. Full-cohort graph applies32MiB cp.add through the same stream context immediately before launch and outside captured event nodes; cache perturbation policy now matches resident confirmation. Independent recomputed B128 means are3.133147444ms(N1) and3.443565664ms(N4). Separate run/clock history and lack of certified cache eviction remain; this is graph span, not CUPTI kernel sum or end-to-end ANNS throughput. The v1 limitations remain attached to v1 only. No further experiment is needed for this audit.

## Final report read-back — audit closed

Read-back time: 2026-11-20T02:48:25.422477+00:00. Current RESULTS.md SHA256: `f27bd83d5eb758b0347389cb9d0246c65b7e61f198960f3c125a7683a2f8b681`.

All8 INT8 v2 table means match independent raw-sample recomputation rounded to6 decimals. The report correctly states all24 output files/21,504 query outputs,3 complete repetitions and same-stream32MiB touch outside graph. The415GB/s quantity is now explicitly a record-consumption equivalent rate, not a measured HBF crossover or whole-system limit; DMA/read-compute contention, record-layout transformation, producer GPU competition and direct HBF-load behavior remain unmeasured. HBM-resident timings do not substitute for these missing paths. Statistical/confirmation cohort, first-B calibration, single-batch union and full-cohort resident boundaries remain explicit. All local evidence/image links resolve.

No outstanding correction within this reviewer’s BIGANN/byte/reuse/INT8/HBF-scope remit. T2I and profiler interpretation retain their separate independent evidence reviews. Audit closed; no new experiment or GPU work was performed.
