# Independent page-search audit and minimum next tuning stage

Scope: source/configuration review of `initial_matrix_v1.json`, `COMPARISON_CONTRACT.md`, deployed Starling and Octopus C5. No NVMe experiments were launched for this audit. Root's initial 48 cases remain unchanged. The following are additional tuning candidates, not measured winners.

## Findings that affect a strongest-compatible claim

1. **Initial screen is valid but deliberately incomplete.** Its 16 page-family points cover both methods, navigators 1/10/25%, L40/100, fixed W16, and use_ratio1 plus .5 at nav10. All have zero node cache. The contract permits remaining memory to be spent on cache, so none alone establishes the strongest page frontier.
2. **Native cache-frequency bug, present in both pinned sources.** `src/page_search.cpp` increments `node_visit_counter[retset[marker].id]` after the frontier-selection loop advances `marker`. It counts one post-frontier cursor entry instead of actual requested nodes. This occurs in all three page-search variants. Cache0 screening is unaffected because `count_visited_nodes` is false. The minimum fix counts each ID in `frontier` under the existing critical section, with `.at()` bounds checking. Original binaries and source snapshots are retained; fixed binaries must have a distinct identity. Parent authorized a build and functional check on cloudsys02 only.
3. **Native node cache is not a page cache.** `load_cache_list` loads each selected node's 512-byte vector and up-to-64-neighbor list into two node-ID maps. On a cache hit, search expands only that node; it does not mark or supply the entire 4KiB page. Search's `page_visited` is per-query deduplication, not retained page content. The `last_pages` buffer only pipelines the previous frontier. O_DIRECT prevents an uncharged OS data-page cache. Therefore this branch currently lacks an explicit bounded cross-query whole-page cache. A claim that *all* compatible page reuse has been exhausted would be false. Test a conventional equal-budget page cache before attributing a cacheable residual to HBF; do not treat adding it as a novel mechanism.
4. **use_ratio is an expansion control, not a read or distance fraction.** For each consumed previous-round page, native code first computes exact distances for all non-anchor vectors. It then expands neighbors of `floor(use_ratio*(p_size-1))` nearest partners. The anchor is expanded separately. Current native metadata confirms 772-byte records and 5 nodes/4KiB page. Thus the five distinct choices are ratios 0,.25,.5,.75,1, corresponding to 0–4 partner adjacency expansions. Ratios between these steps are redundant on this full-five-node layout. Neither .5 nor 1 is intrinsically optimal. The native configuration file defaults to 1; this is not evidence of optimality.
5. **Memory includes training effects.** Node buffers alone cost 772 bytes/node, plus two robin maps. Enabling frequency training adds a 1M-entry 8-byte frequency vector that is not released afterward. The native training alternative contains roughly 100k base samples (~51MB) and temporary results; allocations may remain in the allocator. The measured contract counts launch high-water RSS, so training can change eligibility even when query RSS is smaller. Do not admit a case based solely on `cache_nodes*772`.
6. **Common 512-query cache training can be under-supported.** Native training hardcodes L15/W6/use_ratio1 even when serving differs. After sorting, it fills all requested cache slots, including zero-frequency nodes if training touched too few. The fixed build can export positive frequency counts and selected ranks. Compare the common disjoint query file with the already-built native base sample, and record zero-frequency filler. Larger caches should not be dismissed from a weak training sample alone.
7. **Width tuning differs between methods.** Octopus C5 hardcoded dynamic widths cap at 16, so W32 is redundant there. Official Starling uses fixed width and should include W8 and W32 near a promising recall point. Native memory navigator search L4/16/32 is legal and needs a small follow-up if navigation dominates.

## Minimum staged additions

Use only tune256, same 512 common warmup, timing kind, T8/CPU32–39. Choose L from the closest initial **tuning** point, and then bracket L as needed to meet .95/.99. The provisional L100 examples below are runnable defaults, not preselected winners. Keep each method's memory-feasible Pareto branches.

| Stage | Additional point per native method | Purpose |
|---|---|---|
| Ratio completeness | nav10/cache0/W16, ratios 0,.25,.75 | Completes all five distinct expansion counts alongside existing .5/1; 6 new cases total |
| 256MiB allocation | nav1/cache65536 and nav10/cache16384 | Compare small navigator plus larger cache against larger navigator plus smaller cache |
| 512MiB allocation | nav10/cache262144 and nav25/cache131072 | Spend substantially more of the available budget; shrink on measured over-budget |
| Training sensitivity | Repeat each budget's surviving cache allocation with native base-sample training | Compare against common512; run native sooner if common training has zero-frequency fillers |
| Width | Octopus W8; Starling W8 and W32 | Avoid confusing one width default with a scheduling limit; 3 new cases total |
| Conditional navigator work | mem-L4 and32 only on retained navigation allocations | Resolve actual CPU/I/O tradeoff instead of full Cartesian search |

The four allocation sizes are starting brackets, not certified feasible. For a case over budget, halve cache size until feasible; for a competitive case far below budget, raise toward the remaining measured budget. Retune L after changing ratio/cache/width, because native node caching changes which companion vectors are considered. Select .95 and .99 configurations separately. Maintain original vs fixed training identity and at least one paired nonzero-cache control per method.

The minimum immediate nonzero-cache screen is 8 cases across both methods, followed by at most 4 native-training repeats. It should not become 5 ratios × 4 caches × 3 navigators × 6 L values. The six missing-ratio points and three width points can run before or after the cache screen; all are tuning-only. A result below 10% repeated matched-quality throughput difference closes the tested optimization claim, but it does not close the unimplemented whole-page-cache gap.

## Legal CLI examples

Existing deployed adapter uses the original counter binary. Do not overwrite it while root's initial matrix runs. Fixed cache cases require a separately named adapter/binary, to be deployed only after functional validation.

```sh
# Existing binary: valid ratio and width follow-up, no cache-training bug involved.
python3 /home/kec23008/bc-native-closedloop-20261123/pagesearch/run_case.py \
 --output /home/kec23008/bc-native-closedloop-20261123/results/page-round2-octopus-r025 \
 --split tune --kind timing --method octopus --threads 8 --cpus 32-39 \
 --L 100 --width 16 --budget-mib 256 --nav-percent 10 --mem-L 16 \
 --cache-nodes 0 --cache-train common --use-ratio .25 --target-recall .99

# Same CLI argument surface for the separately deployed fixed-counter adapter:
# --nav-percent 1  --cache-nodes 65536  --budget-mib 256
# --nav-percent 10 --cache-nodes 16384  --budget-mib 256
# --nav-percent 10 --cache-nodes 262144 --budget-mib 512
# --nav-percent 25 --cache-nodes 131072 --budget-mib 512
# Compare --cache-train common / native; preserve --use-ratio chosen on tune.
# Starling width follow-up: --method starling --width 8 or --width 32.
```

## B/C decision limits

Current outputs establish actual closed-loop native search, requested bytes and native batch waves. They do not identify a universal semantic dependency depth, physical NAND senses, or a GPU/HBF bottleneck. Cross-framework builds do not isolate scheduling. The remaining ordinary-cache gap and corrected cache-frequency control must be addressed before calling page-locality/dependency cost irreducible. Conversely, if corrected ordinary methods meet the target without a significant remaining throughput gap, stop that proposed new mechanism; do not rescue it by appealing to frozen top-8 coverage.

Primary sources: [official Starling pinned source](https://github.com/zilliztech/starling/tree/17dc3e8a011533a62374445f53963e951b72883a), [paper-linked C5 source](https://github.com/LeonLee666/starling/tree/5940a781c27e27cb6e1762d70c7c1a4364dc151f), [design-space paper](https://arxiv.org/html/2602.21514v2). The paper evaluates combinations of navigation, page layout and dynamic width; its reported results do not certify this SIFT1M/resource configuration as optimal.

## Follow-up implementation and correctness status

The audit triggered authorized implementation work. The earlier whole-page-cache gap is now addressed by a separate conventional static reader-cache control, whose performance tuning is still parent-owned. Final binaries are `distinct/bin/{method}-search-distinct`, retaining every prior binary version. The full source diff and final hashes are in `evidence/distinct/FINAL_BUILD_MANIFEST.json`.

Two independent upstream defects were corrected: the cache-frequency cursor error above, and incomplete output deduplication. With a large node cache, the same vector can enter `full_retset` more than once. Sorting by distance alone does not make duplicate IDs adjacent when other vectors tie at the same distance. Actual tune queries 123/235 exposed this: IDs 272073/193257/272073 all scored33692, and 195645/274461/195645 all scored70070. The repair selects the first K distinct IDs from the complete sorted native candidate list, preserving precision, traversal and the existing failure guard for fewer than K unique candidates. Both full 256-query regressions passed unique top10, and all 5120 returned distances were independently recomputed exactly in FP64. Invalid earlier outputs remain preserved.

The static 4KiB cache copies cached bytes into the original request buffer; it never exposes shared mutable cache bytes to native neighbor processing. Misses use the original aio path. Mixed batches wait for exactly the number of submitted misses; all-hit batches have zero completions to wait for. Query-local physical submissions/completions/hits are thread-local counter differences, excluding loading/warmup. The original `n_4k` now denotes logical requests including RAM hits; only `physical_requested_bytes_mean` denotes submitted storage traffic. Blocking reader calls remain setup-only for this specific FP32 ordinary-page-search path.

The final distinct binary passed both methods × T1/T8 × zero/mixed/all-hit fixtures: 12 cases, 32 profile queries each, with the common512 warmup. IDs/distances match original cache0 outputs exactly; offset-derived hits and every logical=submitted+hits and submitted=completed identity hold. The fixtures deliberately force cache paths using profile addresses and are **only functional tests**. Real benchmark hot-page lists instead aggregate the native99,899 independent base-sample training frontier counts through the fixed partition map.

Frozen node-ID lists avoid retraining inside serving runs. Training time/RSS and serving time/RSS are separated explicitly. Native nav10 training took33.25s/33.96s and selected150k positive-frequency nodes for Starling/Octopus; the already-exported full ranking also yielded240k prefixes without any new searches. Loading a frozen20k list fits256MiB in the full tune regression, whereas inline training's persistent counter allocations approached/exceeded that limit. This is a static construction artifact, not free serving memory: all loaded node/page data, maps and scratch remain charged to actual process RSS.

The parent observed a large storage/time drift affecting both old and new cache0 binaries. Consequently, the source-level node-cache tradeoff (fewer page mates on hits and fewer miss slots in that beam) is **not an explanation for the observed throughput regression**. Final comparisons require contemporaneous interleaved repetitions. Neither this audit nor the correctness probes establish a B/C residual or a controller benefit.
