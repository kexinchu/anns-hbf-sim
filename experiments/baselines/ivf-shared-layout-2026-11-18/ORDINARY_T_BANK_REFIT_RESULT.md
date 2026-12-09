# Ordinary T layout plus bank refit

The ordinary composition is complete. Original `bank_one_layout.py` was run once on the frozen T1024 page grouping using all32768 training queries, with no test input. An independent audit verified every one of10M vector memberships: the output is a permutation of2M complete capacity5 pages, not a new grouping. Untouched slots and touched-page bank quotas are preserved. All1024 test page counts are identical before and after refitting.

All comparisons below use the same existing native GPU batch128 candidate trace, evaluated as single all-ready queries under the frozen cold full4096B HBF service model.

| Layout | Mean pages | Mean service, μs |
|---|---:|---:|
| Base PCA + trained banks |749.151|20.375354|
| Existing SET + trained banks |759.218|20.846271|
| Existing query metric + trained banks |763.517|20.606396|
| T, inherited banks |773.807|21.438573|
| T, ordinary bank refit |773.807|20.983135|

Refitting saves0.455438μs against inherited banks (2.1244%; paired95% CI[0.258604,0.652271]). It remains0.607781μs slower than PCA (2.9829%; CI[0.417907,0.797655]). The SET difference has a CI crossing zero. Ordinary bank repair helps, but does not remove this grouping's test regression. These are exposed-test diagnostics, not new independent qualification or measured E2E results. The7952 reserved confirmation queries remain sealed for candidate generation/evaluation.

Remote root `/home/kec23008/ivf-shared-layout-2026-11-18/t2i/t_bank_refit_v1/`; `complete.json`, `manifest.json`, `T_trainedbank.npy`, and `independent_audit/summary.json` preserve provenance. Full per-query results remain remote. Local `t_bank_refit_independent_summary.json` is the compact archive. New physical-map SHA `9fe19ffffb50ff6e8c45707a83114012bb79c585bb33a26cb426804bbdb50e37`; independent audit source SHA `f4941696994df3904e53dadcf9c85dcb434c0be596f64a23b98341e389fbfb60`.
