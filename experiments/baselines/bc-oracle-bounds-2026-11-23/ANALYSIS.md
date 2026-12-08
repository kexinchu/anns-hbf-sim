# Reassessing headroom: bounds, oracle contracts, and what is actually known

2026-11-23. This note corrects the inference from the previous native comparison:
large ordinary-cache gains and similar performance between two existing methods
do not establish proximity to an optimum. The valid previous finding is that
the weak-baseline/top-8 argument does not establish a controller benefit.
Whether the remaining design space is small is still unquantified.
Original measured results and their frozen manifests are unchanged.

## A performance bound, not a performance prediction

Let a fixed legal execution policy pi process N queries with the same recall,
precision and memory constraints. Let D_r(pi) be the total required work on
resource r, and C_r its capacity in matching units. Let S_i(pi) be the minimum
weighted semantic critical-path length for query i, and K the maximum number
of active queries. Then, within this model:

T(pi) >= L(pi) = max(max_r D_r(pi)/C_r, max_i S_i(pi), sum_i S_i(pi)/K).

Thus X(pi) <= N/L(pi). Resources include CPU core-seconds/available cores,
GPU operations/compatible-operation throughput, device read bytes/link bandwidth,
requests/IOPS, HBM traffic/HBM bandwidth, and senses on each bank/sense rate.
All contributing work, including navigation, decoding, heaps/top-k, cache lookup,
copies, speculation, repeated reads and maintenance, must be charged where relevant.

The resource term is conservation of service; the span term is the work-span
lower-bound idea. The concurrency term follows because each query occupies a
slot for at least its own span, while at most K slots exist. Startup/termination
and request windows must be treated consistently for finite batches. This maximum
is a LOWER bound on elapsed time, hence an UPPER bound on throughput, not an equality.
Observed queued waits are not weights for a theoretical minimum semantic span.
Implementation barriers are not mandatory semantic dependencies if the allowed
optimization can remove them. Missing true edges can produce a looser relaxation;
inventing mandatory edges can invalidate an alleged global bound.

For algorithm-changing optimizations, define the legal policy set Pi explicitly:

X_best_measured <= X_opt(Pi) <= U(Pi) = sup_{pi in Pi} N/L(pi).

One must either optimize this relaxation jointly over Pi or prove a lower bound
on work/span valid for every pi in Pi. Keeping today's I/O count while permitting
a different search algorithm does not yield such a global upper bound. Taking
the best cache footprint, best codec cost and best DAG from incompatible policies
also does not construct an achievable design. It can only be an expressly relaxed,
often loose bound if the direction of every inequality is valid.

If a valid U/X_best_measured <=1.10, the declared policy class has at most10%
throughput headroom. If U/X_best_measured is large, only the upper bound is large:
existence of a realizable improvement still requires a constructive method/run.
A future-informed oracle outside Pi cannot itself prove a deployable gain.

Physical peak rates give conservative but loose capacity ceilings. An independently
measured attainable rate for a particular access pattern is useful for calibration,
but is not automatically a mathematical capacity upper bound over changed patterns.
Current application bandwidth is not device peak capacity.

## New, timing-free calculation on the existing real profile traces

`account_fixed_trace.py` reads the original native page events and exact frozen
cache rankings, verifies their SHA256 and reconciles inferred misses with actual
successful submission/completion counters. No new search or simulated timing ran.

The oracle contract here is narrow: keep every logical reference, start with the
SAME trained static cache S0, use the same60000 page slots, permit future-aware
retention and in-flight request coalescing, charge all fetched bytes, and allow
consumers to wait. It relaxes control/metadata cost and does not enforce the native
timed schedule. It cannot remove distance calculations, change the graph or layout,
choose a different initial cache, or obtain answers for free.

Let U be the set of referenced pages and C the slot budget. When |U|<=C:

M_min(R,C,S0) = |U minus S0|.

Every initially absent demanded page must be fetched at least once. An offline
policy can evict initially cached pages outside U and retain every subsequently
needed page, reaching that lower bound. If overlapping requests need the same
page, coalescing or delayed consumers permit one fetch. This proves minimum
FETCH COUNT in the relaxed contract; it does not prove minimum latency/QPS.
For larger working sets, optimal replacement accounting requires a suitable
Belady/MIN or admission-aware generalization with explicit initial/staging state.

| Native T8/512MiB configuration | Profile queries | Actual fetches | Minimum fetches | Maximum fetch reduction |
|---|---:|---:|---:|---:|
| Starling, recall target.95 |32|520|518|0.3846%|
| Starling, recall target.99 |32|964|961|0.3112%|
| Octopus, recall target.95 |32|491|491|0%|
| Octopus, recall target.99 |32|938|937|0.1066%|

These are complete32-query logical traces, not the full1024-query address stream.
For Starling.99 there are1788 references,1777 distinct pages,816 distinct initial
cache hits and961 distinct initial misses. Most remaining traffic is first touch
relative to that particular initial cache. The short horizon has little reuse.
This supports a small byte opportunity ONLY for duplicate suppression/retention
on that fixed prefix. It does not bound long-stream reuse, better initial caches,
different search paths, CPU/GPU work, prefetch timing, bank placement or throughput.

## Why an apparently stronger cache oracle can be meaningless here

On the full1024-query Starling.99 run, the measured logical request count is:

230844 B/query *1024 queries /4096 B =57711 references.

Therefore its distinct required page count is at most57711, below60000 slots.
This conclusion does not require the missing full address stream. If an oracle
may see all test requests and freely preload their union, its query-time misses
are ZERO. It still has to perform distance computation/search; no QPS follows.
It also paid/received future query information that the training-selected baseline
did not possess. Free preload excludes a real cost; a longer unseen stream can
invalidate the tiny working-set advantage. All four selected T8/512MiB page
configurations have total1024 reference counts below60000, as `accounting.json`
records. This is a finite-horizon oracle pitfall, not evidence that a realizable
cache policy can remove all production I/O.

A useful comparison must separately specify:
1. Fixed initial cache, measuring replacement/coalescing headroom.
2. Initial cache chosen only from disjoint training, measuring generalization.
3. Future-aware preloading, with fill traffic/startup charged and a long enough
   horizon; reported only as an optimistic relaxation.

The complete profile fits the existing cache payload budget in the accounting
model. An implemented dynamic policy must additionally charge its metadata,
lookup/update costs, staging and the actual total process-memory peak.

## What numerical throughput can and cannot currently be inferred

The actual Starling.99 T8/512MiB result is2660.9289 QPS at119836 B/query,
or0.318875 GB/s delivered host-read traffic. Pipe.99 delivers0.694200 GB/s.
Neither figure is an independent storage capacity measurement, and their access
patterns/work differ. Treating the larger measured figure as a storage ceiling
would make the wrong inference: it is an achieved rate, not an upper bound.

Purely as sensitivity, IF the available read-bandwidth ceiling were1 GB/s and
Starling retained exactly119836 B/query, its bandwidth-only ceiling would be
8344.74 QPS,3.136 times its measured throughput. The1 GB/s is NOT a measured
capacity or an asserted property of this NVMe. CPU, IOPS, memory, dependency and
concurrency terms can make the joint ceiling much lower. Changing the cache also
changes the byte demand, so this is not a global ANNS ceiling.

Likewise, the previously measured49% per-query host-wait fraction cannot be put
directly into Amdahl to claim1/(1-.49)=1.96x QPS headroom. Query work overlaps,
wait includes queueing/scheduling, and the removed interval need not lie on the
batch critical path. A zero-device-wait experiment is useful as a controlled
relaxation, but a finite implementation of that experiment is not automatically
a globally optimal execution or a rigorous mathematical throughput upper bound.

The minimum missing evidence is independent device capacity/latency calibration
at the relevant sizes, locality and queue depth; on-core CPU/GPU service work;
causally released full request streams and unavoidable semantic dependencies;
and a declared long-horizon cache/initial-state contract. The current native trace
has no physical HBF bank mapping or sense counters. Model-based HBF numbers would
require validated parameters, not the existing uncalibrated scaffold.

## HBF-specific form of the same accounting

For a fixed request-producing policy, let d be transferred bytes/query, n_b be
sense operations/query on bank b AFTER legal buffer retention, sigma_b the bank's
maximum sense rate, h the HBM traffic/query, f compatible GPU operations/query,
c CPU core-seconds/query and S the mean unavoidable query span. A steady-state
necessary bound is:

X <= min(B_link/d, min_b sigma_b/n_b, B_HBM/h, P_GPU/f, P_CPU/c, K/S).

Terms with zero demand are omitted; shared channels, command processing and
additional constraints can tighten it. Buffer overlap and same-bank ordering
must be reflected in legal service capacities and the semantic DAG. Host4KiB
requests cannot substitute for n_b. Balanced external bytes do not imply balanced
senses. Cache/layout/scheduling change several demands and spans jointly.

For identical banks, equal per-sense cost and unchanged total senses n, define
eta=Banks*max_b(n_b)/n >=1. The sense-only capacity is
Banks*sigma/(eta*n). Perfect balancing can improve that term by at most eta;
another resource may prevent any corresponding end-to-end gain. This is a
conditional bound, not a claim about the hardware or this unmeasured mapping.

## Revised decision

Do not conclude that optimization space is exhausted. Existing methods' similarity
and ordinary cache gains do not justify that conclusion. Keep the old weak-baseline
controller argument rejected, but reopen quantitative headroom assessment. The only
newly tight result here is the narrow32-query duplicate-read byte oracle. A statement
of “no significant remaining throughput space” requires a valid sufficiently tight
upper bound for the intended policy class, or a declared set of measured controlled
relaxations with appropriately limited conclusions.

Primary model references: [Roofline, Williams/Waterman/Patterson](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html),
[MIT work/span analysis](https://ocw.mit.edu/courses/6-172-performance-engineering-of-software-systems-fall-2018/resources/mit6_172f18_lec8/),
[Belady's original replacement study](https://users.informatik.uni-halle.de/~hinnebur/Lehre/Web_DBIIb/uebung3_belady_opt_buffer.pdf).
New calculation and input hashes: `accounting.json`, reproduced by
`python3 account_fixed_trace.py` after choosing a fresh output path (the script
refuses to overwrite its evidence). No source benchmark result was edited.
