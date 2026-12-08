# Frozen static rule evaluation

10M existing FP32 IP vectors, degree64 fixed graph, 4KiB logical pages, 3 records/page, width16. No query vectors or trace labels enter layout construction.

R0-16: ascending node-ID anchors. Choose unused outgoing neighbor b with highest IP(a,b); d is next highest unused outgoing neighbor. tau=min IP(a,u) over valid outgoing neighbors. Exit candidates are at most16 deterministic directed two-hop endpoints: outgoing slots 0,16,32,48 of a, then slots 0,16,32,48 of those nodes. Deduplicate, exclude used/a/b. Require IP(a,c)>=tau. U(c) counts outgoing neighbors w with IP(a,w)>=tau outside N(a) union N(b) union {a,b,c}. Replace d only for strictly larger U; ties among improving candidates: larger IP then smaller ID. If no d, use improving qualified c vs empty U=0; if no b, fall back. Fill remaining slots with lowest unused IDs. All nodes occur once; no duplication. This is explicitly bounded R0-16, not exhaustive two-hop optimization. Candidate cap chosen before results, no tuning.

Matched local control: identical anchor/b/d/fallback choices without exit candidates. Old graph packing and old trained co-expansion remain reference baselines. Changing earlier assignments changes subsequent anchors; final layout effects are evaluated whole-system.

Fresh2048cal+4096test, seed20261210, bytehash exclude all previous recorded train/eval query sets. Exact10M IP GT, GPU1 only if idle (never GPU0); independent4-query FP64 audit. Each layout L48,64,80,96,112,128,160,192, width16; minpages at cal recall>=.95 selects L. Report actual test recall; retrospective95% interpolation clearly labeled; paired query bootstrap2000. No testing-based layout modification.

Correctness: permutation/inverse; record all exit selection stats; scalar Python packing vs C++ on synthetic graphs, node-only search layout-invariant answers; graph/base hashes. Measure build wall/RSS, pages changed, scores counts. CPU functional logical I/O only, not hardware HBF latency/QPS. Use nice15/idleIO and max8 CPU threads for evaluation; serial builder. Separate directory, preserve originals. Complete result archive local and remote.
