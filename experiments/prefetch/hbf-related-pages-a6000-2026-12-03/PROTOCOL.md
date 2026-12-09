# B=1 related-page pilot, 2026-12-03

Authorized exploratory measurements, not a physical HBF prediction. No edits to anns-hbf-sim or its acceptance gates. Only GPU1 on cloudsys02; GPU0 is occupied. Separate output directory, existing data read-only.

Data: official archived Text2Image first10M prefix, D200 FP32 inner product, degree64 CAGRA graph. Graph SHA checked against archived manifest. Archived BFS permutation regrouped into three records per 4KiB page; a record is 800 vector bytes plus 256 neighbor bytes, leaving 928 bytes padding/page. Not full Starling or new graph building. Permutation inverse checked.

GPU: single query; 1..4096 pages, 128/256-thread score kernels; FP32 (no FMA), warp dot, hierarchical exact top10 reduction. Independently check scores against CPU FP64 and top10 IDs. CUDA Graph amortized repeated warm score+selection and separate 64MiB eviction cold probes. Host input gather/H2D excluded; this measures data already at GPU, not HBF. Cold probes include possible Python submission gaps. B=1 is not Tensor Core multi-query GEMM.

Related-page directory: outgoing graph edges of page members mapped to pages, ranked by edge count (ties by page ID), top32. For multiple demanded pages, reciprocal-rank votes aggregate. This is graph-only; target vectors and future query trajectory do not choose directory entries. Online vote calculation and directory lookup are not included in modeled GPU cost; full directory cap roughly 427MB of IDs plus counts/metadata. Existing graph permutation is 40MB.

Search: exact FP32 CPU reference, pool128, width1, fixed four entry IDs, all page mates scored; 32 test queries, fixed extras 0/4/16/64 and random16. The policy reruns closed loop; scores change frontier. No claim of native CAGRA equivalence. No tuning on these queries, no matched-quality claim, and 32 queries inadequate for robust p99. Ground truth comes from existing exhaustive GPU FP32 prefix evaluation. Report quality differences explicitly.

HBF analytical event scenario: cold pages, 512 independent banks, balanced round-robin bank mapping, service latency 3/10/20/50us, link 100/1000/3000GB/s, QD32/256. Fixed bank latency, service starts on free bank and outstanding-request slot; serialized payload link; slots released on delivery. Whole search sums serial read then score rounds. No physical mapping, packet, controller, media calibration, or host/GPU scheduling cost. This is a declared optimistic screening model. Zero-cost directory/control is a limitation, not demonstrated capability. Existing full simulator gates remain unchanged.

## Follow-up controls and interpretation

After observing that width1 is a weak dependency baseline, add L256 width1/4/16 without extra pages and L256 width16 with 16/64 extra related pages. These are exploratory same-query follow-ups, not fresh held-out confirmation. They test whether ordinary widening covers the alleged prefetch gain. No best-setting generalization.

Important accounting boundary: the measured GPU operator is page score+top10, whereas functional search maintains an L128/256 frontier. Model times omit full frontier merging, GPU adjacency handling, directory selection, dedup, and native device scheduling. They are screening estimates, not complete search times or rigorous lower bounds. Warm and eviction probes bracket two implementation conditions but do not establish a hardware latency interval. Default model uses warm times optimistically; also report cold-probe sensitivity and ideal all-pages-parallel latency+bytes/bandwidth scenario.

The initial 256-thread reduction was too synchronization-heavy. v1 preserves its results; pilot_v2.py uses a warp reduction with the same independent checks. Do not treat v1 vs v2 as an algorithmic ANNS gain. Compute-v2 and all closed-loop policy configurations are reported, including regressions. GPU1 foreign-process guards were clean at all checks; GPU0 remained occupied. Guards do not imply host CPU isolation.
