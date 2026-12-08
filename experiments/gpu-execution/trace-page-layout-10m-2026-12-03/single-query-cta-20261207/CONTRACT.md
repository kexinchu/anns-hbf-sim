# Per-CTA credit retirement
Freeze same Text2Image10M inputs, single-query paths, exact FP32 scores, recall, width/L,32read credits/frames,128ready leases,256MiB query cache,8GiB device capacity and shared producer1CTA32threads + score<=32CTA128threads. All A-demand/A-cache/B/C use same candidates/costs, no graph/page layout changes.

Native fused score writes all outputs, CTA barrier, FREE release, credit fetch_add release (coupled), completion-marker release. Observer uses acquire. Prior implementation already contained per-CTA atomic credit return, while prior simulator deferred reuse until batch end. This revision adds measured completion visibility and explicit producer observation.

Reuse unchanged EventLab/OnlineHbm. Per-page cta_done and observed score_done separate. Producer scans<=32completion flags using a warp; each scan, including an empty scan, is charged and serialized against reserve/publish/dispatch. Snapshot at scan start; notifications arriving during scan require another scan. After observation, release per-page lease and coupled frame, potentially issuing more known reads while other CTAs remain. Split gives the same per-CTA lease optimization, releases I/O frame at publication as before. Epoch merge still waits all scores and GPU batch completion. Retire one scoring batch at a time, common32slot scratch. Track physical I/O slot owners and generations in checks.

Measured per-CTA relative lead: concurrent one-warp GPU observer uses clock64 on one SM for all page timestamps, calibrated by whole-probe globaltimer/cycle delta.64repetitions for each1..32page shape and coupled/split; uniform3vectors/page for timing profile. Real8query score equivalence tested separately. Completion offsets are relative to last observed CTA; common kernel tail is NOT calibrated and is conservatively placed at batch end. Profiles are warm, averaged and not exact full-HBF timeline. General mixed-count batches use the full-page profile. Report this as conditional timing, not a physical hardware proof.

Recalibrate native score stages including release atomic and completion flag; reserve/publish/FIFO/dispatch stages counted. Per-shape fused fresh kernel required for both; cached scoring may choose faster existing fused/unfused candidate. CUDA events measure scoring stages; full query timings remain conditional. No free observer or additional producer resource.

Tune CTA coupled and split on calibration query0 at goal1/8/16/32. Test frozen queries0/1 only afterwards. Include matched-goal8 and crossed selected goals, plus batch-retirement control under identical NEW costs at goal8 and the selected coupled goal. Do not compare new absolute timings to old free-polling model as though only lifecycle changed. No statistical population/tail claim from2queries.

Correctness before large timing: GPU48lifecycle score tests,8real score cases,10000generation state/FIFO/reuse tests; small48cases +4batch controls; malformed ledger tests including early reuse, duplicate observation and occupied-slot overwrite. Immutable original artifacts remain untouched.

Safety: idleGPU0 only, pre/post and per-shape guard; max4nice19CPU workers in isolated /dev/shm. Never change clocks, drivers or other tasks.

Batch retirement also receives the full calibration goal grid: earlier recycling may fragment refill batches and is not assumed faster. Preserve it as a compatible fallback. Report both the direct CTA comparison and the calibration-selected strongest coupled policy.

Producer priority in this implementation: eligible dispatch, publication, reservation, then retirement scan. Observed completion delay includes contention with productive producer work. A different completion-priority policy is not covered; this is not a theoretical bound on per-CTA retirement.
