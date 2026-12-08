# v21: 10,000 conventional graph-search page paths

Date: 2026-12-07. GPU: cloudsys02 GPU1 RTX A6000, UUID GPU-474505f8-4b3d-0ba7-65de-8014425baee0; guard.py excludes competing GPU use.

This is a native GPU **complete search access-trace collection**, using the existing v20 backend, mode 0, beam 128, expansion width 64, no prefetch. It is not an HBF latency simulation or a new prefetch performance experiment. Resident vectors permit collection of logical demand-page sets without replaying the HBF timing model. No timing from this collector is used as HBF response latency.

Dataset: first 10M 200-D FP32 base records from /dev/shm/hbf_gemm25m_base.f32; existing degree-64 CAGRA graph. Existing order/inverse files in /home/kec23008/hbf-blockgraph-2026-11-24. Conventional layout groups nodes by graph-adjacency BFS in groups of 64; pages contain 3 consecutive reordered records (vector + 64 neighbors) per 4 KiB page. Layout and graph were not retrained or changed.

Queries: source /home/kec23008/ANNS-Data/Text2Image10M/query.test.8M.fbin, rows [30000,40000), 10,000 distinct original queries. Existing 176 query vectors appended only for regression; these are excluded from all 10k statistics. Query provenance and SHA256 are saved separately. No exact ground truth was computed for the new 10k; old-query recall must not be extrapolated to them.

All demanded pages are scored, in chunks up to 1024, then merged once per logical wave using the existing GPU kernels. A wave records an unordered page set and the score-ordered list of actual expanded parent node IDs. Page IDs are sorted solely for canonical encoding. Adjacent entries within a wave are NOT sequential transitions. Empty nonterminal waves are retained; the terminal control event is not a wave.

Validation:
- All 10,176 traces: no duplicate visits, no repeated parent expansion, parents were previously read, and exact equality between demand pages and unseen graph-neighbor pages of recorded parents.
- Appended old q144..175: final top-10 IDs and all nonempty demand-wave hashes match v20 no-prefetch full simulator results.
- 64 new queries (0..31 and 5000..5031): independent CPU scoring with identical FP32 reduction order, candidate sorting and beam/expansion limits reproduces every parent list and final answer, including termination.

Analysis: fixed first 5,000 queries for training, last 5,000 held out. Exclude seed wave 0 and first expansion wave 1 from claims about later-page popularity and learned transitions. Future accesses are labels only. Parent-page age refers to the difference between expansion wave and first-read wave. Top-parent transitions are only a diagnostic of the rank-1 expansion anchor, not the full execution sequence.

A bounded structural diagnostic selects the 128 most frequently visited source pages in training after the prefix. Candidates are the union of real outgoing graph-neighbor pages of all 3 source records. For every source visit, exclude pages already read or co-issued in that wave. Compare graph edge multiplicity versus training next-wave hit probability, with minimum 20 eligible training observations (Laplace-smoothed ranking; below-support entries fall back to multiplicity). Evaluate top 1 and top 4 only on held-out queries. This is not exhaustive coverage of the 3.33M source pages, not a policy sweep, and not an end-to-end speedup claim. Count both source-relative and query-wave-deduplicated proposals.

Binary paths.bin format: little-endian uint32 stream. Each query: query_id, number_of_waves; each wave: number_of_pages, number_of_parents, page_ids[], original_parent_node_ids[]. No global header. Exactly 10,176 query records. answers.jsonl gives each query's final top-10 IDs, total pages, and waves.

Reproduce on original remote dataset: bash build.sh; python3 guard.py ./trace_search >run.log 2>&1; OPENBLAS_NUM_THREADS=1 python3 analyze.py >analysis.log 2>&1; OPENBLAS_NUM_THREADS=1 python3 check_and_patterns.py >patterns.log 2>&1. Query source preparation is described above and uses the 8-byte fbin header. Preserve queries.f32 locally on the remote host; do not replace it with the old 176-row input.
