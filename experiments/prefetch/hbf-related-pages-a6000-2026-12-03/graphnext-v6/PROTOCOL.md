# Complete online graph search, graph-related next pages

User clarified A+1..A+k means graph-related pages, not physically contiguous IDs.
k=0 control and k=1,2,3,4. Each demand A is emitted from the neighbor list of a
cached, exact-scored node chosen from the bounded result frontier. Finish that
node's neighbor list, then expand the best unexpanded exact-scored node. Stop
when no unexpanded node remains in the frontier. No ground-truth-based stopping,
fixed page budget, centroid navigation, or fixed-path replay.

Offline, map each page's three nodes' 192 edges to destination pages; exclude
self and retain top32 by count descending / page-ID ascending. A+1..A+k are the
first k unvisited pages in this directory at the moment A is issued. Mark all
issued pages to avoid duplicates. Every fetched page's complete vectors are
scored in FP32 and enter the top-beam frontier; they can change future traversal.
Future adjacency is read only from arrived cached records. Resident graph-derived
page metadata makes the prefetch addresses available before A returns, without
an oracle. ~0.64GB directory/count allocation, maps/visited state and 512MiB
cache are retained; the 2.67GB centroids are freed and never used in search.

Same 10M T2I vectors, 200D FP32 inner product, degree64, existing BFS permutation,
4KiB page / 3 complete records as v4. Full vector+neighbor backing resides on
A6000 for functionality; this is GDDR6, not actual HBF/HBM. Setup/build is outside
per-query timings. All search control and final result transfer are included.
The implementation reuses v4 packing/scoring/Faiss top-k; the node-serial page
issue driver is CAGRA-inspired, not an official CAGRA performance claim.

Tune q80:88 with beam32/48/64/128. For each k choose fastest mean resident wall
at mean recall>=.95; split mode uses the same beam as whole mode. Freeze before
validation q112:144. Historical queries are reused, not a pristine unseen study.
Each configuration: 16-group warmup, 3 complete uninstrumented search repetitions,
1 separate complete profiling repetition. Median of 3 wall measurements per query;
report mean across queries. Keep raw records and any failed gates.

Whole mode fetches 1+k pages then scores them together. Split mode has demand-1
and extra-suffix chunks, two CUDA streams, and compute dependency events. Next
search decision waits for both chunks. At most 5 pages per group; no cross-wave
future address prediction. Profile contains per-group parent node, pages,
expansion count, exact score, score+merge, and gather event timing.

Two full execution modes: native resident (0 delay) and synthetic 20us read
latency injection. The latter executes the same search, gathers, scores,
updates and stopping logic with GPU globaltimer waits before each page copy.
A shared group issue timestamp allows all addresses in the group to be issued
at once; same-bank pages (pageID%512) serialize by 20us. Deadline includes ideal
3TB/s serialization (~1.37ns per page). Two chunks share the SAME issue timestamp,
so split mode does not impose two artificial 20us serial waits. Each page's
observed readiness delta is logged and checked against its deadline.

The injected-mode wall is an actually measured complete emulated search time,
not trace replay or a sum of microbenchmarks. It is NOT physical HBF performance:
spin kernels use GPU resources, actual copies still use GPU resident memory,
and real controller/bank mapping/queueing/write behavior are not calibrated.
With <=5 in-flight requests, saturation of 3TB/s is not asserted.
