# Exact vector-content reuse sanity check

Public real BIGANN frozen candidates; 1024 queries, R=20000, uint8 D=128. Eight consecutive B=128 batches. CPU-only exact 128-byte comparisons.

| Rows | Within-query duplicate bytes occurrences | Cross-query repeated byte occurrences | Cross-query repeated ID occurrences | Extra union reduction from bytes |
|---|---:|---:|---:|---:|
| 0:128 | 1399 | 4156 | 4157 | 1398 |
| 128:256 | 1322 | 2266 | 2266 | 1322 |
| 256:384 | 1083 | 4696 | 4697 | 1082 |
| 384:512 | 1131 | 9540 | 9541 | 1130 |
| 512:640 | 1250 | 2638 | 2638 | 1250 |
| 640:768 | 1526 | 2098 | 2099 | 1525 |
| 768:896 | 1090 | 3208 | 3209 | 1089 |
| 896:1024 | 1310 | 3667 | 3667 | 1310 |

Across batches, content cross-query reuse after within-query dedup: 0.157641%; ID reuse: 0.157588%. Additional union reduction from grouping exact contents instead of IDs: 0.049346% of all candidate occurrences.

Counts redundant candidate occurrences after per-query content dedup, not number of shared pairs or scheduler speedup. Identical bytes with distinct IDs may share distance arithmetic but cannot drop IDs before exact top10 tie-breaking. Fixed contiguous batches; no GPU or I/O-scheduling measurement.

This is content sharing only. It does not rule out locality within cache lines, shared prefixes, compressed representation reuse, or other non-identical-data efficiencies. It is not a bound on whole-system speedup.
