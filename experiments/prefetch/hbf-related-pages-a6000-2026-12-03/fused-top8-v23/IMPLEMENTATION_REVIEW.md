# Implementation and measurement review

## Exact partial top8 without modifying search

During a wave, the expanded-node set is fixed. Every newly read node is unexpanded because its page was unseen. The global best8 unexpanded keys can therefore be updated as Top8(previous best8 union new scored keys), starting from unexpanded entries in the committed frontier. Exact encoded FP32/ID keys retain the original tie rule.

The predictive summary alone does not enforce the real beam boundary. For a summary key k, use:

`rank_all(k) = count(old frontier keys > k) + count(new-wave keys > k) + 1`.

All new-wave keys greater than a top8 key must occur earlier in that same summary, since new-wave keys are unexpanded. The first count is a binary search on the sorted old frontier. Summary keys are identified as old or new by equality at their lower_bound. This avoids serial random reads of expanded[] across the old frontier. Only keys with rank_all<=SEARCH_BEAM and source cache slot in the current scoring batch may emit predictions.

The actual wave score buffer and final frontier are untouched by this predictive summary. The final merge still waits for all mandatory scores and retains the exact common256-key beam. Cached prefetch data is scored only after promotion to a mandatory demand, matching modes10/12 and preserving search paths.

## Exact deterministic packet order

Eight score-ranked source positions,64 original graph-neighbor positions. Enumerate neighbor position first, then source rank. Unavailable/nonfresh source slots are skipped, not replaced using future scores. Already-demanded/seen and attempted pages are excluded. Keep the first64 distinct destinations.

Parallel implementation: shared1024-slot open-addressed hash stores page identity, atomicMin stores its first round-robin ordinal. Block exclusive scan over512 ordinals assigns output rank. Only output ranks<64 acquire attempted tags. This has exactly the serial reference's ordering/set; the CPU auditor uses the independent serial reference and reconstructs every partial frontier from actual completed batches.

Only64 bytes of persistent predictive keys per query are added; the shared hash and scan storage are per-kernel scratch. Real search beam expansion to256 is common to all conditions and is required by the observed recall gate, not a prefetch-only resource increase.

## Retained failed/slow engineering versions

`beam128-build`: original unqualified quality point and initial binary/source where available.
`serial-initial`: smoke outputs from serial candidate dedup, which incurred long serialized global tag checks.
`linear-rank-initial`: parallel dedup with the earlier linear expanded-key scan.

Neither is a formal performance condition. No source rule or prediction budget was tuned from their latency; only mathematically equivalent implementation changes were made. The final binary is frozen before formal runs.

## Host notifications in the event timeline

Each GPU child service is measured with CUDA events. Actual mapped-signal polling/copy and packet deduplication are timed on the CPU. For the submitted child order, a single host stage begins after both that child's CUDA completion and the previous host stage, then consumes the measured host duration. The next GPU dispatch waits until both the CUDA batch and those host stages finish. HBF/HBM events continue during service.

This is a conditional service model, not the wall clock of the simulator process. General simulator bookkeeping and functional materialization remain excluded as in the parent. Empty polls consume their measured check service but do not generate mapped GPU notifications. No kernel or host duration is subtracted from an observed response to infer a faster result.

`gpu_measured_span`, `gpu_child_span`, `host_notify_service` and actual score/merge completion events permit independent reconstruction of this stage. `GPU_busy_ps` is a legacy field for dispatch-service occupancy, including this host stage; it must not be described as pure GPU execution time.

## Validation and fixed experiment

Independent exact CPU replay checks every source packet, candidate merge, expansion list, termination and final answer. Negative source/proposal/commit trace mutations are rejected. Physical ledger audit checks demand ordering, frame conservation, prefetch expiry/promotion and late completion. Formal runs additionally reconstruct each response from mutually exclusive timeline states and check the notification stage against its raw measured services.

Formal process: run_v23.py, then postcheck.py. Modes0/10/12, q5000..5031, B1/B8,2 rotated repeats. Expected384 full searches; same64 active speculative-page cap and8192 global frames. The maximum permitted number of speculative pages is equal, not the actual traffic: report reads and rejected proposals explicitly.
