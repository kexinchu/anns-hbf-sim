# Primary complete-search protocol

The user's A+1..A+k means graph-related pages, not physical consecutive pages.
Keep v4 beam=128, node-expansion width=64, existing BFS layout and full FP32
scoring. k=0,1,2,3,4. No centroid navigation, distance quantization or future
query knowledge. One demand page A plus up to k uncached graph-related pages
are fetched and scored at a time. Every actual prefetch can change the next
search frontier and its subsequent path. No replay-derived headline timing.

For each A, an offline top32 directory aggregates edges from its 3 nodes into
destination pages; sort by edge count descending, page-ID ascending, exclude A.
Take the first k unread targets. Retain the directory/count allocation (~0.64GB),
ID maps, expanded/visited state and 512MiB logical query cache. Free centroids.
All full vectors and neighbor records are read via cache after actual gathers.

A node-expansion batch chooses the best 64 unexpanded exact-scored nodes from
the top128 frontier, just as v4. Its known demand pages are processed in small
1+k groups, skipping already read pages. Once all required pages from that
batch are satisfied, choose the next node batch using the resulting frontier.
For k=0, verify final IDs and complete visited-page sets against archived v4.
Search rounds (node batches), node expansions and page-read groups are distinct.

40 predeclared queries: 80:88 and 112:144, INCLUDING difficult queries 86/87.
All configurations use the same beam128/width64. Main: whole-group scoring for
k=0..4; also demand-first/extra-suffix two-stream overlap at k=4. Do not claim
an exhaustive optimum for split k=1..3. Each query/config: 16-group warmup,
3 complete uninstrumented timings and a separate complete profile. Report
mean over 40 per-query median wall times, mean recall@10 and quality gates.
These are reused historical queries, an exploratory sample rather than an
unseen benchmark. No per-query ground-truth stopping or page-budget cutoff.

Native0 executes all data copies, exact scoring, frontier updates, termination,
and final answer/state transfers. Native20 does the same with inline synthetic
read deadlines: issue timestamp shared across the group; each page waits at
least 20us, same-bank pages (pageID%512) serialize, plus ideal 3TB/s transfer
serialization. Both split chunks share the same timestamp. Every profile page
logs its actual readiness delta; audit it against its causal deadline. Up to
5 active pages; no bandwidth-saturation claim.

Native20 is measured end-to-end latency of a running emulator, NOT physical
HBF/HBM performance: A6000 backing/cache uses GDDR6 and GPU spin kernels consume
resources. Real HBF controller, bank mapping, request granularity and path are
not calibrated. Setup/index building is excluded from serving latency.

Initial width1 pilots (smoke, tune, tune48, partial tunelarge) are preserved,
including recall failures. They changed navigation from v4 and are NOT the
primary comparison. The larger-width1 probe was stopped after recognizing this.
The final search.cu restores width64; search-width1-pilot.cu records the pilot.
No failed gate is silently relabeled as a successful tuned configuration.

Primary data directories:
- primary0-hard: q80:88, native0
- primary20-hard: q80:88, native20
- primary0: q112:144, native0
- primary20: q112:144, native20

The prior PROTOCOL.md describes the initial width1 pilot, superseded here.
