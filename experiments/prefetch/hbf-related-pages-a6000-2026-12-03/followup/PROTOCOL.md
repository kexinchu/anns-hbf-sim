# B=1 multi-page follow-up protocol

2026-12-03. User authorized A6000 measurements and hypothetical HBF latency screening. Prior discussion-only constraint is superseded for this task. Existing anns-hbf-sim sources and acceptance flags are unchanged.

## Workload and representations

Use existing official-prefix Text2Image 10M, D200 FP32 inner product and degree64 graph. Existing BFS permutation; three 1056B records in a 4096B page, 928B padding. Full vectors and adjacency, no PQ search. This is a functional page-expanding graph search, not native CAGRA or a complete Starling implementation. Four fixed entry vertices; globally bounded frontier256; exact-score page mates join the frontier. Queries32:48 tune,48:80 validation relative to test.npy; GT indices add512. Earlier pilot used test[:32]. No statistical p99 claim.

Ordinary widths4/16/32/64/128. Related-page widths16, extras16/64, count/normalized/diverse-source coverage rules. Additional centroid16 rule ranks graph-shortlisted pages by query inner product with FP32 page means. Each policy reruns adaptive search. Directory selection uses only static graph metadata and present query, never GT or future trajectory.

Directory top32 IDs+uint16 counts costs about640MB for 3.33M pages; inverse/order arrays80MB combined. Centroid rule additionally requires2.667GB FP32 means. These fit an illustrative8GiB service budget with small frontier, query caches and <=32MiB double staging, but this is analytical capacity accounting, not a GPU allocation audit. On-demand CPU directory/mean construction substitutes for offline construction and is subtracted from online control timing. Final GPU scorer receives only data whose pages are marked returned. The CPU reference still has backing arrays for payload and independent checking; this is not HBF hardware residency.

## Measurement boundary

The fresh A6000 benchmark measures full FP32 scores plus sorting/merging with an existing256-candidate frontier. Lexicographic score/ID tie order. Test13 shapes1..4096 pages; distinguish CUDA Graph replay and event envelopes with host launch gaps. Measure D2H frontier bridge separately. The implementation uses full lexsort, not a claim of optimal selection. Existing warm top10 timing is not substituted for frontier256 timing.

CPU control timing includes candidate expansion/selection, graph-to-page mapping, dedup and related-page selection; excludes scalar reference scoring and frontier sorting, replaced by measured GPU costs. Python scheduling/data structures are an actual prototype cost, not intrinsic algorithm cost. CPU shares the host with other tasks; no CPU isolation claim.

## Model and overlap

Separate transparent cold-read scenario inspired by the existing simulator's resource boundaries; it does not inherit EventLab tests or calibration.512 banks, bank=page_id%512, fixed media service3/20/50us, serialized payload bandwidth100/3000GB/s, outstanding32/256 released on delivery. Heap events schedule media-ready and delivery separately. No warm media cache, channel-specific physical mapping, thermal or packet calibration.

Compare tile4/16/64/256/512/1024/2048/4096 and serial versus two-buffer pipelines. One tile read batch overlaps one compute batch; next read waits for buffer release. No overlap across unknown-address round barriers. All bytes, including speculative ones, are paid. GPU top256 is composable across tiles for unique scores/IDs; final decision occurs after all tiles. This explores one feasible conservative scheduling policy, not the optimal asynchronous frontier.

`device_scenario_ms` includes read+GPU composition but omits CPU control and bridge, so it is not end-to-end. `host_controlled_ms` adds measured control and bridge, replacing actual PCIe payload supply by hypothetical HBF service; it is a conditional hybrid prediction, not measured physical system latency. HBF-to-HBM delivery bandwidth is treated as the stated effective payload rate, not an independently calibrated GPU write port. Sum of per-shape medians and CPU observations is not an integrated latency measurement.

Select configurations and tiles on tune only at common mean recall>=.95, report actual recall and validation. Additional width64/128 and centroid are exploration within tune, not a preregistered confirmatory trial. Final closed-loop GPU-score validation checks rounding against CPU trajectories on two held-out queries for every configuration; it does not certify all queries.

## Provenance and isolation

GPU0 occupied; never used or interrupted. GPU1 measurement waits for no foreign process; check before every shape and at end. A waiting attempt timed out without GPU measurements and is retained as occupied_attempt.log. Initial CPU list-membership implementation stopped only its own process; preserved initial_partial_traces.jsonl. Replaced list membership by equivalent set membership, reran all initial configurations, then appended new configurations. Compare overlapping old/new answers and page sequences. No other experiment files modified.

Additional resource sensitivity: QD16384 and32768 banks at20us/3TB/s removes the artificial52.4GB/s outstanding-window ceiling of QD256. These are scenarios, not claims about HBF specifications.
