# Independent T2I confirmation CPU audit

PASS:270 answer arrays /61,440 query outputs and90 archived route arrays agree with original references. All10 method/B cohorts cover2048 queries×3 repeats. Frozen choices reproduce calibration median selection, all raw means match summary and sampled device usage stays below32GiB.

| B | Method | Mean endpoint ms/batch |
|---:|---|---:|
| 128 | grouped_fast | 27.283691042 |
| 128 | cublas_mw1024 | 25.962677833 |
| 128 | fused16 | 23.158884042 |
| 128 | cut_sep | 16.475582938 |
| 128 | cut_fused | 15.184415625 |
| 1024 | grouped_fast | 51.539427000 |
| 1024 | cublas_mw1024 | 42.264321000 |
| 1024 | fused32 | 79.215653333 |
| 1024 | cut_sep | 31.781639167 |
| 1024 | cut_fused | 36.034822167 |

All methods retain recall@10=0.993798828125. Output checks are set equality under the established T2I contract.

- Outputs independently audited as top10 sets, not score-bitwise parity; exact routes retained for repeat0 and runtime comparison asserted for all repeats. Per-repeat route hash in confirm agrees with archived repeat0 route.
- Complete configuration/range coverage plus CONFIRM_COMPLETE log/summary supports completion. confirm.json itself has no complete flag or run-time source ledger; summary source SHA is post-run provenance, not proof sources were immutable during confirmation. Current changed/unavailable source files are listed explicitly.
- Tuning uses separate existing validation queries; original2048 confirmation cohort was historically observed. This is not pristine scientific holdout or a global-optimum claim.
- Ordinary endpoints include GPU timing-event records, reported stage values are envelopes and cannot be treated as kernel-active sums. No new GPU work performed.
- List/query partition pipeline and BIGANN main results are outside this confirmation checkpoint; source ownership/marker review is separate and their completed outputs remain to audit.

Additional source preservation check: all11 files in t2i/confirm-source/SHA256SUMS, including3 imported dependencies, match their snapshot hashes. This preserves reproducibility; the post-run ledger is still not a runtime immutability assertion.
