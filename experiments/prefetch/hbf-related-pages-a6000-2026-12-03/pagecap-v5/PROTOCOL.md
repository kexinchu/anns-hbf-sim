# Strict small page groups, 2026-12-03

New user-authorized exploratory A6000 GPU1 experiment. Does not overwrite prior
v4 measurements or change anns-hbf-sim gates. The complete original v4 bounded
FP32 scoring, top-k, page packing and setup code is reused. The new driver changes
the search scheduler to a bounded page frontier; this is not official CAGRA and
is not a semantics-preserving optimization of the v4 node-frontier algorithm.

N=10M Text2Image, D200 FP32 inner product, degree64, archived BFS permutation,
three full records per 4KiB page. Full vectors and adjacency reside in the modeled
external tier. GPU backing is a functional stand-in; it is not actual HBF traffic.
GPU service metadata includes FP32 page centroids (~2.67GB), top32 page directory,
maps and query cache. Raw vector results are scored exactly in FP32, not PQ.
Centroid routing is an approximation and is not a lower/upper bound on page scores.

Each wave fetches one demanded page from a 512-entry page frontier plus 0/2/4/8/16
additional pages. Rule0 selects additional pending frontier pages (ordinary width).
Rule1 uses graph edge-count from the demand page top32 directory. Rule2 ranks
the same directory by query/centroid inner product. Rule3 uses a fixed hash order
on that directory as a negative selection control. Metadata selection costs count.
Every arrived page's vectors enter exact result top128 and its real cached
adjacency generates new page candidates. Unknown vectors are never scored from
the backing. New candidates are ranked by page centroids; a discovered candidate
dropped from the bounded queue is not reinserted, a declared beam-search choice.

Prefetch and score use either whole group or demand-first/extra-suffix two-stream
organization. A wave completes before generating next-wave addresses. The
conditional HBF model allows both chunks in flight, GPU consumption after return,
finite QD/banks/link, and at most two chunk buffers. No future-address oracle.

Page-budget checkpoints 64..8192 are fixed stopping controls, never recall-based
online stopping. Test each at its actual recall; tune selects fastest >=.95 mean
recall, validation failure remains a failure. Reused historical queries are an
exploratory sample, not independent unseen confirmation. Prior checkpoint answer transfers remain in cumulative timings; the final checkpoint
answer copy is outside the timer. Profiling is separate.

Default HBF 20us,3TB/s,QD256,512 banks; 3/50us sensitivity. At <=17 in-flight pages
and B1, peak bandwidth is not a realistic application rate. All predicted total
times preserve measured host/selection/control residual and replace resident
gather+compute with modeled HBF+measured compute. Negative residuals invalidate
points, not clamped. One-profile estimates carry instrumentation uncertainty.

No physical HBF, HBM calibration or billion-scale claim. New strict page-frontier
curves and old strong v4 wide results are different algorithms, not paired speedups.


Extension after the initial scan: no 8192-page configuration reached mean recall
0.95 on all 16 tuning queries (best 0.88125). Preserve this failed scan. Extend
0 extra, 2/4/8/16 centroid extras, and 16 ordinary/count/hash extras to 32768 pages;
include both whole and split execution for 16 centroid extras. This is an adaptive
parameter-range extension using tuning queries only. Independent exhaustive ground
truth verification and CPU trace/payload validation precede extension.


The 32768-page extension also fails the .95 tuning gate (best .8875). Freeze
six diagnostic configurations at 8192 pages on q112:144: baseline and +16
ordinary/count/centroid/hash, plus +16 centroid split. This validation is not a
claim of a tuning-selected .95 point.

Additional quality-preserving control: replay the archived v4 whole-round
traces for those same q112:144, retaining all visited pages and exact final
selection semantics. Repartition each already-known demand wave into 1/3/5/9/17
page chunks; use freshly measured A6000 warm score/top128 kernel costs. Model
one or two chunk buffers, at most group-size active reads, finite banks, and
next-wave generation only after all current-wave compute. Two buffers can hold
up to 2*group pages, while in-flight reads are capped at group. This is a
conditional fixed-trace prediction, NOT a new end-to-end native timing. It
excludes unmeasured extra per-chunk dispatch overhead and therefore describes
an ideal captured-payload execution. Original v4 measured control residual is
retained. Warm synthetic micro inputs may not reproduce score-distribution,
cache and clock effects of every real chunk. Graph search rounds remain fixed;
IO chunk count is reported separately. No related-page prediction advantage
can be inferred from ordinary regrouping.
