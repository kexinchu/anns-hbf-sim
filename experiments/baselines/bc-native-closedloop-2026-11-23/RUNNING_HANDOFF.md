# Live execution checkpoint (approved cloudsys01)

User explicitly authorized isolated cloudsys01 CPU/NVMe tests. No need ask again. Home `/home/kec23008/bc-native-closedloop-20261123`, NVMe `/mnt/nvme-pg/gc-anns-kec23008/bc-native-closedloop-20261123`; shared measurement.lock serializes query/load/build windows; CPU32-39. Scope native CPU ANN, not GPU/HBF.

Three agents active: bc_aisaq_native (cacheplus bugs/completion guards), bc_pagesearch_native (frozen node cache/topK distinct/page cache), bc_pipeann_native (independent audits, currently cross-review page-cache patch). Do not spawn extra agents. Sources, old binaries, invalid output retained.

Completed native tuning: initial48; AiSAQ BFS L/W/T32 (requested175/400k actually upstream-capped100k, annotate); full-inline15 + 256budget50k-cache6; corrected page common512 node-cache anchors18; page health8; guarded Pipe expanded70 (SQoff all codecs, T1/T8, widths/memL, nativebeam, nav25).

## Major live findings

1. Initial Pipe SQaffinity shares8SQ+8workers on8cores; off was4.6-5.4x faster at two initial PQ points. Refined all codecs with off, do not treat default as intrinsic limit.
2. Page original/fixed cache0 same configs/outputs/reads but QPS fell~3.8k to~1.5k after full4GB index deployment. Detailed `pipeann/NVME_PHASE_DRIFT_AUDIT.md`: same reads, block r_await2.5-2.9x larger; not patch. Temperature decreased, no observed idle external I/O/CPU. Cause not established; no SMART privilege. Do not mix early/late QPS, do not mechanically normalize. Final shortlist must interleave same-phase repeats + fixed anchor.
3. AiSAQ upstream BFS arbitrary10% cap. New `run_case_cacheplus.py` enables `bfs-uncapped`, `hybrid` (training positives then BFS fill), native `sample`, preserved BFS. Hybrid175k actual175k~251MiB; uncapped400k~449MiB. Compact two arms output/cacheID identical.
4. AiSAQ full/auto sample/hybrid initially SIGSEGV due local driver calling search before official aisaq_init. Source fixed in separate cacheplus_v2 binary/adapter, full125k and auto both arms now pass exact outputs. Old failures remain invalid.
5. AiSAQ graph/PQ completion lengths were not natively checked. Agent building separate cacheplus_v3 exact AIO/uring completion guards. **Final selected repetitions/counters should use v3 after verification**. Current tuning requested bytes only; v1 compact functional path remains usable for screening.
6. Page training frequency counter upstream used wrong retset cursor instead of requested frontier; fixed two methods preserving critical and fresh counters. common512 training covers~7k/9k positives and fills150k with zeros -> weak, not residual.
7. Two frozen native99,899-base-sample cache artifacts now exist: `pagesearch/cache-artifacts/{starling,octopus}-nav10-native-150k/cache_artifact.json`. All150k selected positive. Build33s each, peak~270MiB, **construction separately accounted**. `run_case_frozen_cache.py` loads artifact prefixes10k/20k/150k, no retraining.
8. Native large node caches returned duplicate IDs! Exact equal-distance duplicates separated in full_retset; old adjacent-only dedup fails. Agent fixing **before K truncation**, full sorted candidates→firstK distinct, preserving distances/traversal. Invalid test/tune outputs never salvage. Not a reason to weaken uniqueness assertion.
9. Node cache skips page companions and consumes frontier slots, changes query flow/quality. Agent added separate ordinary reader-level immutable4KiB static page cache (native search/mates unchanged), with physical miss/completion counters distinct from native logicaln4k. Basic cache0/mixed/all-hit audits passed exact output+counts; distinct topK version recompiling and independent Pipe agent reviewing. Needs final deployment/preflight before tuning.

## Currently running / stopped coordinators

- **Running** PID4097878: `tuning-aisaq-cacheplus-compact-v2` using `aisaq_cacheplus_compact_v2.json`,48 validated compact points; last observed19/48 valid. It uses cacheplus v1 binary (same valid compact semantics); later guarded v3 shortlisted revalidation required.
- **Stopped intentionally** PID4095260 `tuning-aisaq-cacheplus-v1`,6/58 rows4valid due full/auto initialization failures. Child allowed to finish; keep partial output, no complete marker.
- **Stopped intentionally** PID4098395 `tuning-page-frozen-v1`,4/36 rows1valid due duplicate IDs. Child allowed to finish; must rerun36 with distinct version once ready.
- Pipe70 complete. Other root matrices complete. Agent preflights/builds use same lock, may run currently; do not overlap benchmarks outside lock.

## Prepared matrices / scripts

- `aisaq_cacheplus_v1.json`58:48compact+10full/auto. Extract noncompact10 and switch adapter to cacheplus_v3 after agent guard ready for fresh output dir.
- `page_frozen_v1.json`36 (T1/T8 × two methods ×nc0/20k/150k ×L20/30/60), rerun corrected distinct adapter once available.
- Need page static whole-page cache budget anchors (suggest nav10~8k pages for256MiB /~64k pages for512MiB, observed total RSS decides), then conditional ratio0/.25/.5/.75/1 (5nodes/page), width8/16/Starling32 and memL4/32. T1 andT8 appropriate; avoid full Cartesian.
- Pipe refinement70 done; near .95 best4bitnav1 L20 and8bitnav10 L20; .99 near4bitnav10/1 L70 and8bitnav25/10 L70. Need narrower L (e.g50/60) and winning codec beam + width controls, then repeat shortlist in common epoch. `all_tuning_snapshot.json` contains70 complete plus other phase snapshot.
- `collect_matrix_rows.py --root HOME --output HOME/all_tuning_snapshot.json`, then scp local, aggregates rows with phase/completion. Local file exists; do not print raw huge JSON.
- `SELECTION_PROTOCOL.md` frozen before heldout: target.95/.99 admits tune>=.955/.9925, each family/budget256/512/T1/T8. Shortlist2 (increase if necessary for noisy/shifted results) +two tuning repeats; freeze selection manifest before test1024. Five shuffled test blocks, actual recall/budget pass every point, no test-based retuning. Counter/profile arms separately; no universal dependency-round scalar.
- Need final selection generator, test/profiling matrices, analysis/report, independent cross-reviews. **No final test1024 run yet**. Profile32 correctness only; cohort historically exposed, not fresh unseen dataset.

## Storage/provenance

Full AiSAQ3files4,128,139,940B deployed/hash checked. To retain5GiBfree, Pipe resident-only rabitq8 code directory144MB copied+verified to home/staging/resident-codecs/rabitq8 and replaced originalNVMe dir with symlink. No query-time code I/O, graph unchanged. Last NVMeavailable5,449,854,976B (>5GiB by81MB), total activeNVMe~8GB; don't add large data. Full compressed archive2.45GB remains home. Source archives on02 preserved. Pipe nav25 runtime74MB is home-only resident navigation; variants onNVMe symlink originalgraph. All native tests O_DIRECT paths verified.

Memory citation final required: MEMORY.md51-58; rollout01a1d1e3-a138-70d3-94be-daa688750356. No memory modifications requested or made.

## Later update

- Compact48 finished48/48 valid. Pipe near-target48 finished48/48 valid.
- Distinct-node-cache matrix36 (`tuning-page-frozen-distinct-v2`) finished36/36 valid.
- AiSAQ v3 aligned-mode guard source/lifetimes audited and functional pairs pass. Normal modes compact-resident/full-aisaq/auto-resident/auto-aisaq supported. Unaligned compact-aisaq external-PQ EOF-tail mode explicitly NOT a tested candidate; no false completion claim for that path. Final repeats use v3 adapter; old v1 compact screening remains valid for candidate discovery only.
- Page final distinct+static cache audit12 paths/T1/T8/zero-mixed-all passed and independently signed. Before-K distinct fix validated256queries per method5120FP64 distances. Six hotpage ranks nowready at pagesearch/page-cache-artifacts/{method}-nav{1,10,25}-native/page_cache_artifact.json. Native-node-cache240k artifacts at cache-artifacts/{method}-nav10-native-240k. All8 T8 allocation probes fit caps (see CACHE_READY.md). Root pagecache_grid_v1.json56points uses T8allocs nav1/20k,nav10/6k,nav10/60k,nav25/40k; T1 expands to40k/20k/80k/60k respectively; eachL20/30/60+cache0controls. T1 resource eligibility measured, not assumed.
- **Now running coordinator PID4128895** run_sequence.py --queue remaining_queue_v1.json. Ordered matrices: guarded full/auto AiSAQ10 -> ordinary static page-cache56 -> native nodecache budget fill12. Output dirs tuning-aisaq-full-auto-guarded-v3, tuning-pagecache-grid-v1, tuning-page-node240-v1; shared log remaining-queue-v1.log. Node fill includes240k bothT and100kT1 (prefix samefrozenrank) L30/60. Other root matrix processes finished or intentionally stopped.
- Pipe nav50 build finished on02 (148,231,192B runtime); agent deploying home-only plus variants pq/rabitq4/rabitq8-nav50, no01query yet. Need12 native anchors T1/T8 ×3codecs ×L20/60; observedRSS decides512 feasibility. Newrandom sample, notsame-seed causalablation. This is final nav expansion; do not growfurther.
- Agents now preparing profile analyzers (Pipe scriptdone +docs; AiSAQ stage/FP64 scriptsdone; Page scriptrequested). Final profile32 must trace_limit32 forPipe, requirecompleteevents; old32trace actuallyonlyfirstquery, correctlymarkednullfor31. Pipelineobservedcompletion ishost observation notdevice timestamp. AiSAQ PQinterval includescompute and cannotbe purewait. Final full1024counter arms stillneeded.
- `make_revalidation.py` drafted: takes all_tuning_snapshot.json,selects2 per32cell from explicit post-drift phases, normalizesAiSAQtoV3, repeats3fresh tune blocks with pre/post immutableStarlingcache0L40 anchors. Oldscreen QPS not pooledinto finalranking. Need add final pageconditionalgridphase and nav50 matrix, inspectmissingqualitycells. Final selection/testgenerator stilltodo. No heldout1024performance yet.
# Latest checkpoint (supersedes older text below)

Cloudsys01 authorization is explicit and resolved. Do not ask again.
Root `/home/kec23008/bc-native-closedloop-20261123`.
`tuning-revalidation-v1` is running with frozen `run_matrix_v2.py`, 444 cases
(146 candidates x3 plus6 anchors). At latest local check310/444 were valid;
first two anchor post/pre ratios were1.0161 and1.0367. Original PID4174852.

The active `finish_native_confirmation.py` supervisor waits for that matrix, freezes
selection from tune only, then runs `final-v1-test`, `final-v1-counters`,
`final-v1-profiles` serially. Read `confirmation-supervisor-status.json` and each
matrix `progress.json`/`complete.json` for actual current state. Do not duplicate
launches. It aborts on a failed stage. No test-based retuning.

After all execution completes, run `archive_final_results.py --root ROOT --output
ROOT/final-native-results-v1.tar.gz` on01. It includes all revalidation/final raw
trees, matrices, runtime fingerprints and page/node cache rankings. Copy the
archive and its `.json` checksum locally and to02, extract in NEW directories.

Independent offline tools are ready:
- Pipe agent: `pipeann/analyze_final_comparison.py` + 9 passing selftests; complete
  five-block qualification, anchors, paired bootstrap, cache-off output parity.
  Also `extract_timing_bytes.py` and `analyze_profile_trace_v2.py`.
- AiSAQ agent: `aisaq/audit_final_outputs.py` + positive/negative tests; all-engine
  FP64 audit on02 using ROOT/data/base.fbin+manifest/query/truth. Also
  `extract_compact_timing_bytes.py` and `audit_cache_repeatability.py`.
- Page agent: `pagesearch/analyze_page_profile.py`, exact cache rank required;
  `pagesearch/FINAL_CLAIM_BOUNDARY.md` explains claim limits and compatible gaps.

Send existing agents the completed archive/selection paths for ACTUAL audits,
then synthesize final metrics/RESULTS.md and have them independently review it.
All timing bytes can be read directly for fixed-layout Pipe and certified
compact-resident AiSAQ; other AiSAQ modes require separate true-length counters.
AiSAQ caches freeze policy/training inputs, but reconstruct lists per process;
retain and compare list/set hashes, don't call the lists pre-frozen. Its cache
training is excluded from query QPS but included in process peak RSS.

`REPRODUCE.md` and current `EXECUTION_STATUS.md` are written. Original
`ARTIFACT_MANIFEST.json`/`PREPARATION_REPORT.md` are historical preparation records,
not current authorization state. Write a separate final artifact manifest.
Final response needs the single memory citation block (MEMORY.md51-58,
rollout01a1d1e3-a138-70d3-94be-daa688750356). No memory edits requested.

# COMPLETED — supersedes all running checkpoints below

All execution and offline audits completed; three independent reviewers passed
`RESULTS.md`. Use that report, `FINAL_REVIEW.md`, `EXECUTION_STATUS.md`,
`final-analysis-v1/all_cells.csv` and the verified raw archive. Do not restart
the supervisor or repeat benchmarks. Final conclusion is scoped stopping of
the old witness/controller argument, not global rejection of B/C or HBF+ANNS.

