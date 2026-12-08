# Actual candidate byte accounting

All 1024 real queries have fixed R=20000 and D=128. Physical addresses preserve both file namespaces. Interval unions split132-byte records at4-KiB boundaries and de-overlap before counting; duplicate records are not implicitly counted twice.

|Definition|Mean bytes/query|p50|p99|
|---|---:|---:|---:|
|raw_vector_union_bytes|2560000.000|2560000|2560000.00|
|id_union_bytes|80000.000|80000|80000.00|
|record_union_bytes|2640000.000|2640000|2640000.00|
|required_4k_page_bytes|42214756.000|41967616|66005688.32|
|actual_nvme_read_bytes|80026848.000|76353536|160359628.80|
|gap_overread_bytes|37812092.000|34822144|96237035.52|

Mean required unique pages: 10306.336914. Across all required page occurrences, record-byte occupancy is 6.253737% and raw-vector-only occupancy is 6.064230%. Mean of per-query record-page efficiency is separately 6.610481%.

Duplicate record-start occurrences: 0; overlap-deduplicated bytes: 0. Thus R×132 happens to equal the verified union here; it was not assumed. Cross-page record occurrences total 640219, mean 625.214/query.

The vector-only numerator is128 bytes per distinct physical vector; the record numerator additionally includes its4-byte original ID. The query itself adds128 bytes/query separately. Required4-KiB pages and actual gap-inclusive NVMe reads are different supply scenarios. Page occupancy is a byte union, not a count of record start slots.

For later measured resident-GPU service comparisons, report vector-only, full-record, and required-page bandwidth crossovers separately, using matching query/batch aggregation. These byte counts do not establish HBF bus traffic:4 KiB is the present SSD trace read granularity/layout, not an assumed HBF physical page, sensing unit, bank mapping or legal partial-read policy. Do not infer a shared HBF mapping or transfer the NVMe gap overread to it.

Per-query counts, page-occupancy distribution, ratio-of-sums and per-query-efficiency distributions, input digests and exact definitions are preserved in byte_accounting.json. This calculation read trace metadata and exported IDs only; no GPU or vector-storage replay ran.
