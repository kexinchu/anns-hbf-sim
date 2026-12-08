# Existing multi-round IVF evidence: read-only inventory

Verified by bounded SSH reads on cloudsys02, not by running an analysis or retrieval. No cloudsys01/A-machine access, corpus reads, GPU work or new experiments. This inventory does not replace the active 1B geometry/native/bank path.

## Positive finding: a real dependent application run exists

Remote root: `/home/kec23008/AgenticOS/TierAgentMem` on `cloudsys02.engr.uconn.edu`.

`results/exact_wavefront_reuse/controlled_concurrency.json` is a saved completed run, not a concatenation manufactured by this review. Its final marker is `complete: true`; its events contain request IDs, application arrivals, search ready/start/end, LLM start/end/output and request finish. Search events include query strings/vectors, returned IDs/scores, per-list accesses with hit/victims/start/end and cache-before/after lists. I inspected its header, a search event and terminal marker rather than recomputing totals.

The current `scripts/collect_controlled_concurrency.py` wires an actual FlashRAG `IterativePipeline(iter_num=2)` to four application controllers and one FIFO retrieval worker. Search waits on the worker result; generation calls return their actual output to the controller. This is evidence for controller-dependent retrieval, not independent public ANN queries arbitrarily concatenated. Current source is corroboration, not a newly established binary/source hash binding for the historical acquisition.

Important limits are explicit in `results/exact_wavefront_reuse/controlled_concurrency_audit.json`: 8 arrivals, 16 searches, 16 LLM calls and 8 finishes; **9 searches repeated earlier completed pilot searches, so `independent_cohort: false`**. The embedded acquisition description still says held-out, and must be overridden by this later audit. This is controlled closed-loop concurrency, not a production arrival distribution. The audit reports 256 cache accesses checked, 2.052 GB previous-stage overlap missed by ordinary 1 GiB whole-list LRU, but this is gross observed overlap, not net policy benefit or bank-buffer savings. Its `exact_topk_verified` is false. The later `controlled_text_exactness.json` certifies 16 queries' text hashes only; do not silently upgrade that to independent ordered-ID/score equivalence.

`results/controlled_concurrency_pilot/` and `results/controlled_concurrency_warm/` contain earlier partial event streams and vectors. Directory listings show no completion marker there. They must not be merged with the completed run to increase sample size or complete a causal chain.

## Existing ordinary-cache counterevidence is stronger than overlap alone

`results/cross_framework_rounds/results.json` exists and contains real per-request framework runs, query strings, LLM outputs, ordered list IDs, returned IDs and retrieval phase durations under a 10M IVF-Flat nprobe16/top5 setup. Its source analyses operate on these saved request groups, not on newly synthesized arrivals. The file is a single long JSON line; future inspection should use bounded field selection rather than `head`.

`results/exact_wavefront_reuse/temporal_cache_equivalence.json` and `scripts/check_temporal_cache_equivalence.py` were read directly. For Self-Ask/IRCoT/Iterative, the saved comparison reports 90/186/128 queries. At each of 1 GiB and 4 GiB, previous-query-list protection and generic LRU have zero differing access events, including victim sequence/state checks and matching event hashes. This is a specific whole-list-policy equivalence on the saved serial stream, not a universal proof against retention. It does show that a generic cache can absorb apparent lineage locality completely.

Other existing result filenames were confirmed, but not independently reanalyzed here: `full_trace_replay.json`, `storage_wave.json`, `logical_count_retention.json`, `ranked_retention.json`, `wave_multiplicity.json`, `warm_wave_execution.json`. They are discovery pointers, not new verified performance claims. The former English meeting brief `paper/exact_wavefront_reuse_meeting_en.md` is currently **zero bytes**; its remembered contents cannot serve as live evidence. The nonempty Chinese review is `paper/exact_wavefront_reuse_zh.md` and documents both useful results and provenance failures.

## What is still absent for a bank-residency test

These artifacts establish application-level next-query exposure and whole-IVF-list access semantics. The inspected schema does **not** record a 4 KB physical page issue stream, bank/tag ownership, two-slot admission/overwrite, sense commitment, response/drain completion or GPU/GDDR retained-sector state. Whole-list timing cannot be expanded into measured per-page timing. The index here is also a different 10M IVF-Flat workload, not the current 1B PQ candidate pipeline.

The smallest missing evidence is a same-run, version-bound mapping from each dependent search's list/record requests to ordered physical 4 KB requests, together with the declared page/bank layout and a causal page-residency/eviction schedule. A modeled reconstruction would have to be labeled modeled and charge all intervening traffic; real physical hit claims need actual tag/overwrite observations. Independent output-ID/score exactness for this completed concurrent run remains another unresolved gate. No new collection is proposed or authorized by this inventory.

## Strong compatible combination and present conclusion

Ready-query batch deduplication, shared page/list materialization with independent rescoring, and equal-budget global LRU/GPU-data retention must be the baseline combination. Batch dedup cannot merge a future LLM-dependent query before it exists without speculation; ordinary retained data can nevertheless satisfy that future demand once exposed. Keeping data in GPU/GDDR and keeping a tag in an HBF bank are different states and resource budgets. Protecting a bank page may evict another useful page and cannot be credited with all gross overlap.

There is a concrete existing application trace worth preserving, but **no inspected artifact yet demonstrates an HBF-specific residual beyond that strongest combination**. The serial case already has explicit ordinary-LRU equivalence; the concurrent case shows capacity competition but lacks a net policy comparison and bank causal trace. Therefore neither “no real multi-round workload exists” nor “multi-round bank retention is a new mechanism” is supported. This finding does not justify changing the current 1B experiment or launching a new run.
