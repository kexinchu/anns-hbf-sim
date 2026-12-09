# Status — 2026-12-03

COMPLETED on cloudsys02.engr.uconn.edu under explicit user authorization. 10M vectors;100k training queries;first512/2048 validation/test retained;new independent4096/4096 calibration/test;fixed-L node-only ablation;width16 control;independent correctness and output audits;paired uncertainty analysis. See REPORT.md and RESULT_TABLES.md.

Primary conclusion: at interpolated recall@10=.95, trace layout vs graph packing at width4: pages-2.31% (CI includes zero),waves-8.84%. At width16: pages-7.78%,waves-12.51%,both CIs exclude zero. Compared with node-only graph packing at width4, total scoring grows76.51%. This is a functional closed-loop CPU/logic-I/O result, NOT physical HBF or GPU-search throughput.

Initial selected settings failed held-out .95; failure retained. Follow-up selected settings all pass .95 but achieved recalls differ. Matched-.95 tables are explicitly retrospective adjacent-L interpolation, not measured single settings. Bootstrap1989/2000 valid draws;11 out-of-range draws excluded.

Resource controls:8 nice10 CPU threads;GPU1 only for guarded exhaustive GT;GPU0 untouched;no unrelated process terminated. Original graph/data unchanged. Final output audit91 files passed;maximum logical read-once cache91.11MiB/query;common256MiB/query budget sufficient for all measured settings. Both GT rounds independently checked on4 queries with FP64 exhaustive search,all top10 sets agree.

Remote:/home/kec23008/trace-page-layout-10m-2026-12-03. Full training traces/layouts retained there. Local results/ includes per-query outputs,logs,manifests and summaries. No experimental task left running.
