# Causal SIFT1M queue snapshots

Run ` /Users/kexin.chu/miniconda3/bin/python hnsw-prefetch/build_traces.py` from Ongoing-Idea.

Each `{split}_causal.json.gz` contains a JSON list of query records:

- `query_id`: original benchmark test-row ID.
- `demands[t]`: new HBF vector IDs requested by wave t (upper-layer vector copies bypass HBF).
- `predictions[t][r]`: currently unvisited, non-HBM adjacency vector IDs of the known candidate at rank r (zero based; at most 8).
- `queue[t][r]`: source node of that rank group.
- `parents[t]`: actual current expanded node, or -1 for entry initialization.
- `compute_counts[t]`: distances evaluated in this wave including upper-resident nodes. Upper navigation before layer 0 is not included.
- `answers`: unchanged top-10 results; all sets checked against native FAISS.

Snapshot order is important: pop current parent, identify and mark the entire current wave visited, snapshot the already-scored candidate queue, then calculate current-wave distances and insert newly qualifying candidates. No current-wave distance is visible in predictions. Queue entries whose known score already exceeds the current stopping threshold are filtered because that threshold can only decrease. Graph adjacency is HBM metadata under the existing model; its lookup and scheduler processing still require explicit cost accounting in latency sensitivity.

Predictions may overlap across ranks. They exclude current demand and any earlier visited node. Physical page duplicates must be coalesced by the simulator after applying a shared layout. The candidate's own vector was already read; predictions reference its neighbors. All query layouts are fixed independently of held-out query results.

The `holdout` split is newly drawn with seed 20261116 excluding train4096, validation256, original test1024, and prior confirm1024. Query-content exclusion is also asserted. Previous confirm is now development evidence, not a fresh confirmation for this new mechanism. Train and validation must drive policy fitting/tuning, and final holdout must not drive adaptive policy changes.

Known future demands and answers in these offline records exist solely for replay, validation, and explicitly named oracle policies. Online policy inputs are limited to demands through t, predictions/queue at t, and simulated bank/buffer state.

Two-hop extension: `frontier_nodes[t]` is the entire newly discovered current wave, including HBM vector copies; `frontier_predictions[t][r]` lists currently unvisited non-HBM neighbors of that wave node before its distance is computed. No ordering by its unknown distance is permitted. The stored graph order is original adjacency order. Reading an additional layer-0 adjacency row touches up to 32 int32 entries =128B; actual cost and concurrency must be modeled. `predictions` and `frontier_predictions` can overlap and must be deduplicated by physical page.
