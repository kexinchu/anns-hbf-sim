# Native navigation-residency overlay (not yet executed)

Source-only implementation based on the read-only frozen GustANN `b/revisions/formal-affinity-v4/src`. All builds, tests, numerical analysis and timings must run on cloudsys/kexin-server; no local compilation or benchmark has run. This directory changes neither the old experiment nor anns-hbf-sim.

`base/` is the downloaded formal source. `overlay/` contains replacements preserving relative `src/` paths; `driver.cpp` is the separate endpoint driver. `make_overlay.py` is a source transformation for reproducibility, not an experiment. `overlay/nav_cache.inc` is hand-authored and included by hybrid.cu.

## Hard limits and GPU event diagnostics

`BC_DEVICE_BUDGET_BYTES` sets the enforced algorithm-device-byte ceiling (actual device use minus measured initial context); the old `BC_DEVICE_BUDGET` is a compatible fallback. Both initialization and post-workspace checks throw on violation. CPU pinned staging retains `BC_PINNED_BUDGET`. Budgeting is a capacity ceiling, not physical out-of-core proof.

`BC_GPU_EVENTS=1` enables persistent CUDA events allocated once per TaskRunner. `BC_GPU_EVENT_STATS=<json>` emits per-repetition stage spans and interval counts. Navigation separates host-UVA page landing, data-ready merge/PQ/frontier, and request D2H feedback. Terminal rerank separates H2D payload/metadata and data-ready distance/top-k. Query input and PQ/entry are also separated. Elapsed events are consumed after existing stream-completion checks; no extra per-kernel synchronization is introduced. This opt-in diagnostic pass must be separate from uninstrumented endpoint timing and output-equivalent. Stage sums across contexts may overlap and are not CUPTI active-interval unions or SM utilization.

## Legal configurations

Common to every compared arm: `BC_DEFER_RAW=1`, identical PQ, canonical R64 graph, entry policy unless explicitly varied, beam L, terminal R, query windows, staging, worker caps and total GPU budget. Optional `BC_RERANK_R` and `BC_ASYNC_REFINE` work without full resident adjacency now.

- Codes + record-page cache: no `BC_SPLIT_ADJ` or `BC_ADJ_CACHE_IDS`; use existing `BC_CACHE_IDS`/`BC_CACHE_PAGES`. Do not set `BC_RAW_FBIN` when the page cache is supposed to retain adjacency too: packed raw pages contain no edges.
- Partial adjacency + residual page cache: `BC_ADJ_CACHE_IDS=<ordered uint32 IDs>`, `BC_ADJ_CACHE_NODES=K`; compact rows retain all 64 canonical neighbors plus degree, exactly 260 B/node. The dense GPU lookup costs 4N B; an identically sized host lookup is separately reported. Ordinary popularity and criticality use exactly the same code with different ranking files and same K. No node replication, no edges pruned and no score/stop changes.
- Full adjacency residency: existing `BC_SPLIT_ADJ=1`; mutually exclusive with partial cache. Retain this baseline whenever budget permits, also after tuning lower PQ precision at the common recall floor.
- Author pivot navigation: existing `BC_NAV_PREFIX`, compatible with every above cache organization; not a substitute for testing cache-first expansion. Existing pivot lookup runs once to choose entry, not repeatedly throughout traversal.
- Packed terminal raw data: `BC_RAW_FBIN=<raw fbin>` is legal with any deferred arm. Raw-page cache hits can accelerate rerank but NEVER satisfy an adjacency demand. This is an independently declared physical layout control, not a free advantage assigned only to one arm.

Ranking files must contain at least K unique valid node IDs. `BC_ADJ_CACHE_NODES=0` is valid with a ranking path and allocates no adjacency lookup. Every nonzero cache is immutable during each measured run and trained without test-query access.

## Important correctness details

- Full-resident adjacency remains the sole condition allowing TaskRunner to skip the loader wholesale. Partial residency always submits/polls the loader. The loader marks a true cached-adjacency node as a hit, supplies every miss from the canonical physical index, and retains the existing visibility gate until completion.
- `copy_page` avoids touching an unavailable host payload on adjacency-cache hits. `merge_data_kernel` selects full resident rows, then compact GPU adjacency cache rows, else the explicitly arrived page buffer. Unify records expanded IDs/PQ scores instead of reading exact vectors whenever deferred refinement is on.
- Packed raw cache and adjacency-cache maps are distinct; a raw-only hit cannot suppress a navigation read.
- Terminal refinement, top-R selection, actual pinned staging and every exact raw-page request are shared across all arms and fully timed. Partial adjacency hits do not obtain raw vectors for free.
- Device allocation accounting includes compact rows + dense map and all deferred refinement buffers. The old pinned-memory check conditioned on full adjacency was fixed to depend on deferred refinement. Actual allocator/device peaks remain mandatory.
- The canonical implementation still returns to host between GPU navigation steps. A cache hit removes external data supply, not the host/GPU handoff. No cache-first multi-hop/persistent-kernel benefit is claimed by this patch.

## Instrumentation

`BC_NAV_STATS=<json>` writes per-repetition totals:

- `navigation_node_requests`: demanded navigation nodes after entry initialization;
- `external_node_requests`: misses in full-adjacency, compact-adjacency and valid full-record caches;
- `adjacency_hits`, `record_page_hits`, `full_resident_hits`;
- `submitted_host_control_waves`, `nonempty_external_waves`.

These are **not interchangeable** with all logical expansions or hardware-critical-path rounds. The common preloaded starter expansion may precede the first submitted demand wave; use the complete expanded sequence for actual logical expansion count. An ordinary context wave can contain multiple queries, and several contexts may execute concurrently.

Optional `BC_NAV_WAVE_TRACE` emits `rep,cid,query_base,count,round,active,miss,adj_hits,page_hits,full_hits`. Existing per-node `BC_GATE_TRACE` adds `gpu_adjacency_cache_hit`. Trace/profiler passes remain separate from timing passes. New counters do not bypass physical transfers and do not model sense/banks.

## Mandatory remote gates before performance claims

1. Build against the complete upstream/frozen formal source tree; do not compile these six files without its headers, dependencies and original compile definitions (particularly COPY_DATA).
2. With identical graph/PQ/entry/beam, compare no-cache deferred vs partial-hot vs partial-critical vs full adjacency. Save full expanded sequences, top10 IDs, distances and counts. Require exact path and output equality when only cache residency changes.
3. Exercise K=0, a small sparse K with both hits/misses, and full adjacency. Verify a cached node never reads host adjacency and an uncached node cannot consume before actual delivery. Compare record-page and packed-raw variants; no false adjacency hits from packed raw cache.
4. First compare all-expanded refinement against the known original coupled output/path. Then freeze a shared terminal R at the quality gate. Pivot changes entry semantics, so independently calibrate L/R and report actual held-out recall.
5. Record allocation ledger plus true peak after query workspace is created; fail above the same budget. Retain unused capacity as legitimate workspace/page-cache capacity and account each arm's extra directories.
6. Use fresh unseen queries: parent protocol train0:4096, calibration4096:4608, test4608:8704. Prior evaluation traces that now lie inside the declared training interval may train rankings; no final-test traces may do so.
7. Page-cache popularity should follow actual training raw/record demands under the common deferred-R policy, not merely all expanded nodes when only R are refined.
8. Retain author pivot+ordinary cache, ordinary hot-adjacency, full residency/lower-code precision and native compressed CAGRA controls. No singleton “critical” win over a weak whole-record cache establishes novelty.

The full expanded binary format is repeated int32 `[rep,cid,local_query,count]` followed by `count` int32 node IDs, native little-endian on the measured server. The query field is LOCAL to the driver input slice, not the source file. Add the offset from the archived driver command to recover source rows. For a legacy offset=512/count=4096 run, local [0,3584) maps to training source [512,4096); local [3584,4096) maps to calibration source [4096,4608) and must be excluded. Choose one repetition and enforce query/data bounds.

Legacy `BC_SPLIT_ADJ` uses presence semantics: leave unset to disable and set `1` to enable. For compatibility, even string `0` retains the original full-residency behavior; `BC_DEFER_RAW=0` alone disables only the new independent flag.

Existing page caching is static. A strongest dynamic-cache comparison must retain useful freshly supplied record pages across navigation and terminal refinement; this overlay does not implement dynamic LRU insertion and cannot claim that ordinary caching is exhausted.

## Runner and build status

`build_remote.sh` is the actual remote-only isolation/build entry supplied and executed by the asset reviewer. The latest frozen-source + overlay compilation and native-driver link succeeded remotely; this is build evidence only, not a CUDA-runtime or recall result. Parent owns GPU scheduling.

`run_validate.py` is a remote-host-guarded runner, written but not executed at source handoff. Example (substitute real frozen training ranking paths and a fresh output directory):

```bash
python native/run_validate.py --mode semantic --out results/semantic-001 \
  --hot rankings/hot.u32 --critical rankings/critical.u32 --page rankings/page.u32
python native/run_validate.py --mode calibration --out results/calibration-001 \
  --semantic-report results/semantic-001/semantic_audit.json --adj-nodes 65536 \
  --hot rankings/hot.u32 --critical rankings/critical.u32 --page rankings/page.u32 \
  --pivot pivots/author-prefix --gt /path/to/exact_ids.npy
```

Run with the remote gpu-anns Python environment. `--gt-start` gives the absolute query-row offset for a subset GT file. `--mode all` runs semantics then calibration. Calibration can run separately only with `--semantic-report` pointing to a passed report with matching driver SHA and input identity; `--mode all` enforces its own semantic gate. Every mode refuses queries outside [4096,4608); held-out test is intentionally not implemented.

Semantic mode uses 8 queries and no final R cap, compares complete expanded sequences and bit-identical IDs/distances/found counters, plus a separate CUDA-event diagnostic pass. If the ranking contains N rows, it also tests the compact cache at all nodes. A separate correctness-only fixture drawn from calibration paths ensures mixed hits/misses and must never be used as a performance cache ranking. Packed raw is not covered.

Calibration freezes allocations using L1536/R128 per-arm actual GPU peaks, subtracts a global record-cache map plus 64MiB reserve, and fills the residual with trained record pages. Partial-adjacency K defaults to 65536 or explicit `--adj-nodes`; `--adj-fraction` is optional and secondary. Hot rankings must contain at least K rows; the critical set must contain exactly K rows because its training objective is capacity-specific. Hot and critical use identical K. This is one declared allocation point, not an exhaustive allocation optimizer. It calibrates L512/768/1024 × R64/128 at sample-mean recall >=.965, records failures, and selects the lowest median actual endpoint time. Every timed case uses a warmup and three repetitions by default. No trace or GPU event instrumentation is enabled in calibration timing.

The runner refuses any existing CUDA context on target GPU1. During a case it polls all CUDA PIDs, preserves the observations, and on target-GPU interference terminates only its own newly launched process group. Other GPUs are recorded as shared-host context, not killed. A busy preflight exits 75 without starting a benchmark. An observation timeout does not by itself trigger restart; three consecutive monitor failures invalidate and stop only that owned case.

### Missing strong controls (must not be renamed into novelty)

- The common record backing is 4KiB containing one raw vector plus its adjacency. A separate compact-adjacency backing (up to 15 complete 260B R64 rows per 4KiB page) plus ordinary page cache can recover substantial storage/granularity savings. It is not implemented here. Do not attribute a compact-row versus full-record capacity advantage to criticality.
- Same-K ordinary-hot and critical adjacency rankings isolate selection policy within the same compact representation; they do not replace the compact-adjacency page-cache baseline.
- Dynamic LRU/retention of newly supplied record pages, cache-first multi-hop GPU expansion, and pivot+cache combinations trained on their own pivot paths remain compatible strong controls. Static record caching and entry-only pivot do not exhaust them.
- Low-code-precision full-resident graphs and official CAGRA remain required at each budget where they reach recall. The 8GiB semantic full-residency control is not an 8GiB throughput result or a 4GiB competitor.

Runner source-review follow-up: case configs record SHA256 of cache rankings and all matching pivot-prefix artifacts, rechecked after execution. The semantic gate additionally compares capped R64 deferred versus the mixed adjacency fixture at the same L, requiring identical complete expanded paths and final payload. Calibration requires this gate as well as uncapped equivalence.

## Frontier correctness revision (2026-12-03)

New driver SHA256: `9339754664fcb425e91dfc5868830b8cf50d6fe9f025b82aec930593fb2d9ed0`.
Remote CPU compilation/link succeeded; no GPU runtime validation has been performed for this revision. Old driver and overlay are preserved under `revisions/pre-frontier-fix/`; failed allocation evidence remains untouched.

`unify_kernel` now excludes lanes beyond the valid frontier and stops at the smaller of the compacted queue size and search width. This changes common search semantics, so all earlier binary-bound semantic and calibration gates are stale. The initial pivot kernel output and host translation are range-checked; invalid requests report stage, round, context and query. Set `BC_DEBUG_ENTRY=1` for local/global pivot diagnostics. The mapping parser no longer hides `fscanf` inside an assertion.

Source regeneration is `python make_overlay.py` then `python add_events.py`, followed by the existing remote build script; `make_overlay.py` invokes the idempotent `fix_frontier.py`. Do not run this over a live experiment or rebuild while another agent owns the binary.

After the root assigns an idle A6000 window, rerun the common semantic gate (the following IDs are correctness fixtures only, not a trained-performance comparison):

```sh
ROOT=/home/kec23008/hbf-nav-residency-2026-12-03
/home/kec23008/miniconda3/envs/gpu-anns/bin/python "$ROOT/native/run_validate.py" --mode semantic --out "$ROOT/native/semantic-frontier-001" --hot "$ROOT/rankings/frequency.u32" --critical "$ROOT/rankings/frequency.u32" --page "$ROOT/rankings/frequency_onehop.u32" --semantic-nodes 16384
/home/kec23008/miniconda3/envs/gpu-anns/bin/python "$ROOT/native/validate_pivot.py" --out "$ROOT/native/pivot-semantic-frontier-001" --pivot "$ROOT/pivot/pivot_100000"
```

The pivot gate compares coupled/deferred/partial paths and answer bytes, mixed hit/miss, capped refinement, logged entry translation, and a deliberately invalid global mapping that must fail before record reads. It launches no held-out queries. Its generated adjacency set is correctness-only. Passing this gate does not qualify recall or validate pivot-specific performance rankings. Independent pivot training and calibration remain necessary. The exact current binary/input identities are written into the reports.

## Full training-path refresh after a semantic change

`refresh_training.py` is prepared, not GPU-executed. It requires the common semantic report for the exact current driver/input identity. Original timing metadata was read on cloudsys02: `train512` used L768/B512/one context/source0:512; `coupled_path4096` used L768/B4096/one context/source512:4608. Only source0:4096 is eligible for training.

The refresh preserves L768 and uses the actual intended 32-query groups with four contexts, 4GiB budget, no page/adjacency cache, no pivot, deferred terminal R128. R128 restricts terminal rerank, while complete navigation expansions are recorded. It uses a single uniform expanded source for all 4096 queries, verifies the existing first entry2175604, and never invents or drops step0. The run's full outputs, hash/config, memory gate and isolation guard remain available. No calibration or held-out query is launched, and trace/instrumentation timing is not a performance result.

```sh
ROOT=/home/kec23008/hbf-nav-residency-2026-12-03
/home/kec23008/miniconda3/envs/gpu-anns/bin/python "$ROOT/native/refresh_training.py" --out "$ROOT/native/training-frontier-001" --semantic-report "$ROOT/native/semantic-frontier-001/semantic_audit.json" --old-paths "$ROOT/rankings/train_paths.npz"
```

This regenerates canonical4GiB training directly; it makes no eight-query equivalence assumption. Optional `--verify-full-adj` additionally executes all4096 queries with 8GiB full adjacency and requires per-query expanded paths plus IDs/dist/found bytes to match the canonical4GiB run before publishing the training manifest. It does not replace the canonical run with an unverified faster supply path. Old/new path comparison, if requested, covers all4096. Refresh does not overwrite existing rankings: frequency/onehop and conditioned cache artifacts must be regenerated from the new `train_paths.npz` and bound to `training_manifest.json`. Pivot-specific training remains separate.

Runtime update: the new binary's `semantic-frontier-001` and `pivot-semantic-frontier-001` gates both passed on the authorized GPU1 window, including the deliberate invalid-map rejection. Reports are mirrored locally under `evidence/semantic_frontier_audit.json` and `evidence/pivot_frontier_audit.json`. This is eight-query correctness evidence, not whole-training path equivalence. The first refresh attempt was rejected before GPU launch by the newly explicit query-interval contract; that failure is preserved. `refresh_training.py` now explicitly declares `allowed_rows=(0,4096)`. The fresh-idle retry targets `training-frontier-002`; its watcher defers to any foreign GPU1 context.

Training refresh completed: `training-frontier-002/training_manifest.json` records the new-binary 4GiB source0:4096 run, 3,179,582 expanded visits, and exact per-query equality with all4096 previously corrected training paths (`changed_queries=0`). This is full-training evidence rather than extrapolation from the eight-query correctness gate. No8GiB shortcut was used. The export SHA256 is `b9bdd189f448fa1459e5e70bdf0ade24b5f5e0b7e1473955f73a3c0520dc9754`. The manifest is mirrored at `evidence/training_frontier_refresh_manifest.json`; endpoint performance remains pending. The guarded watcher exited and GPU scheduling was returned to root.

## Pivot-specific training (prepared, not executed)

Use `refresh_pivot_training.py` only after root assigns a GPU window. It requires both the current common semantic gate and a pivot gate matching the exact driver/input identity and all three pivot artifact hashes. Source queries remain0:4096; L768, B32×4, R128, no caches, 4GiB. It checks all4096 logged local→global translations against `map.txt`, then verifies every expanded path begins with that mapped node.

Unlike the no-pivot resident starter, **the pivot's first original-graph node goes through `submit_ssd` and must be charged**. The export declares `training_entry_kind=pivot_per_query`, `first_chargeable_step=0`, `initial_entry_chargeable=true` and writes `entry_ids.npy`/`pivot_local_entry_ids.npy`. It does not pretend there is a shared scalar training entry. The page-cache ranking and any conditioned adjacency must be trained from this pivot-specific export, including step0; the allocation runner's `--pivot-page` must refer to that ranking.

```sh
ROOT=/home/kec23008/hbf-nav-residency-2026-12-03
/home/kec23008/miniconda3/envs/gpu-anns/bin/python "$ROOT/native/refresh_pivot_training.py" --out "$ROOT/native/pivot-training-frontier-001" --pivot "$ROOT/pivot/pivot_100000" --semantic-report "$ROOT/native/semantic-frontier-001/semantic_audit.json" --pivot-semantic-report "$ROOT/native/pivot-semantic-frontier-001/pivot_semantic_audit.json"
```

This script has only been prepared and syntax-checked remotely. Do not reuse no-pivot rankings to claim a strong pivot+cache combination.

## Common visited-seed and unique-terminal revision (pending GPU validation)

New CPU-built driver SHA256: `e961f1d76715c90e2beaf76eb5a84809d8833b44a60d25699961e2241109895c`. Prior driver933... and its overlay remain under `revisions/pre-unique-fix/`. Source regeneration through `make_overlay.py` (now including `fix_unique.py`) then `add_events.py` was checked remotely against the compiled overlay byte for byte. No GPU run has yet used this new revision.

The full pivot training attempt exposed197 queries with duplicate answer IDs.3084 expanded paths revisited a node, always their initial pivot entry; duplicate result distances were equal. This is preserved under `pivot-training-frontier-001/train_pivot_deferred_4g/{duplicate_audit.json,entry_revisit_audit.json}`. Its export remains invalid and has no completed training manifest. The three non-pivot workspace probes passed; the pivot probe failed the same unique-output gate. Do not train or claim performance from those invalid pivot outputs.

The fix seeds **every arm's** initial mapped request in the bounded frontier with its PQ score and visited bit before first expansion. This consumes a frontier slot and may change search paths/recall; it is not asserted bit-equivalent to earlier search. Deferred refinement still dumps the real expanded trace, then keeps the first occurrence of each vector ID before selecting top-R unique IDs. Scores move with IDs, and unique candidates preserve original encounter order. Shared coupled-result insertion also rejects an already-present ID with a warp-uniform return. Actual navigation revisits, if any, remain in the trace; they are not silently erased from I/O accounting.

All common/pivot semantic gates, full-training paths, rankings, budgets and calibrated results must be rerun for this hash. Include regression queries known to revisit the pivot entry (e.g. training source12,15,39), as well as the prior calibration correctness slice. The new source has only CPU compilation and static review evidence so far.

Current-revision update: e961... passed `semantic-unique-001`, `pivot-semantic-unique-001` including source12/15/39 regressions, and both complete4096-query training exports. No-pivot paths remain exactly equal across all4096 to the prior corrected source (3,179,582 visits); pivot source has3,145,705 visits and strict unique answers. Valid new provenance lives in `training-unique-001` and `pivot-training-unique-001`. Fresh rankings are `rankings_unique001`, `rankings_conditioned_unique001_K65536_M342486`, and `rankings_pivot_unique001`. Four-arm matched allocation/calibration is now running under `calibration-unique-001`; no final performance claim is made until its gates and frozen test complete.

Final scoped evaluation completed: `calibration-unique-002` evaluated all24 predeclared configurations with each-repeat calibration recall>=.965 qualification. Frozen `final-unique-001` independently tested4096 queries×3 repetitions per arm; all passed strict .96. Codes/hot/critical selectedL768/R64 and had recall.9701171875; pivot selectedL1024/R64 with recall.9690185546875. Median host-RAM/PCIe endpoint milliseconds per4096 queries were7584.30,7676.17,7692.34,10178.90 respectively. These results show no measured endpoint improvement from the tested critical-cache or pivot allocation.

Separate trace/event passes completed for all arms. `model/bounds-unique-001` passed phase classification and physical-copy, byte, navigation and wave conservation for all four traces. At the explicitly conditional512bank/12us/3TBps point, critical versus ordinary residual-hot reduces only15 external waves while increasing actual4KiB deliveries by10668 and frozen-order two-slot LRU modeled senses by10678. Cold device work floors are54.576ms(hot) versus54.528ms(critical); this0.048ms difference is a lower-bound difference, **not an HBF end-to-end saving**. Sensitivity artifacts are retained without additional scans. All GPU and CPU jobs from this agent have finished; scheduling was returned to root. Small result JSONs are mirrored under `evidence/`.
