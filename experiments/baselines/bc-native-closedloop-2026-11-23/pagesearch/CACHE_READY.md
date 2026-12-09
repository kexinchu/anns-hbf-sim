# Strengthened page baselines ready for matched tuning

All cloudsys01 paths start `/home/kec23008/bc-native-closedloop-20261123`. Keep the existing common lock and parent-controlled experiment order. These are ordinary software baseline extensions and upstream correctness repairs, not a new HBF/controller design.

Final binaries: `pagesearch/distinct/bin/starling-search-distinct` SHA256 `5d0b49821031e7f47db14300b16c32dd67d9087319f865f1ee49c8042b67b539`; `octopus-search-distinct` SHA256 `3e50e32477f70e95bf58fc383459f099abafd34489f8da0baa82a03f3385602d`. `evidence/distinct/FINAL_BUILD_MANIFEST.json` binds full patches to original commits. Original, cachefix, cachefreeze and pre-distinct pagecache binaries remain separately preserved.

## Final adapters

- `pagesearch/run_case_frozen_distinct.py`: native node cache with corrected training counts and distinct topK; optionally import a frozen list. It recognizes the pinned original training binaries' lineage, because final-output dedup and the disabled reader-cache option do not alter the training frontier counts.
- `pagesearch/run_case_pagecache.py`: conventional static full-4KiB cache; node cache is explicitly disabled. Cache hits copy to native query buffers and keep page mates/control flow. Reports both logical requests and actual submitted/completed storage bytes.
- Previous `run_case_frozen_cache.py` is retained for provenance but its large node-cache results can have duplicate IDs under equal-distance ties. Do not use it for final measurements. Earlier invalid outputs/timings cannot be repaired post hoc.

Example whole-page case:

```sh
python3 /home/kec23008/bc-native-closedloop-20261123/pagesearch/run_case_pagecache.py \
 --output /home/kec23008/bc-native-closedloop-20261123/results/NEW_CASE \
 --split tune --kind timing --method octopus --threads 8 --cpus 32-39 \
 --L 60 --width 16 --budget-mib 512 --nav-percent 10 --mem-L 16 \
 --cache-nodes 0 --page-cache-pages 60000 --use-ratio 1 \
 --page-cache-artifact /home/kec23008/bc-native-closedloop-20261123/pagesearch/page-cache-artifacts/octopus-nav10-native/page_cache_artifact.json
```

For a node-cache case, use `run_case_frozen_distinct.py`, replace the two page-cache options with `--cache-nodes 240000 --cache-artifact .../pagesearch/cache-artifacts/octopus-nav10-native-240k/cache_artifact.json`, and preserve the other resource/search controls. The same frozen ranking supports smaller positive prefixes, e.g.10k/20k/150k/200k. Actual serving RSS must pass its budget.

## Frozen construction artifacts

For each `{method}` in `starling,octopus` and `{nav}` in `1,10,25`:

- `pagesearch/cache-artifacts/{method}-nav{nav}-native-150k/cache_artifact.json` and `cache_ids.bin` hold the native ranked node list. Full positive frequencies are in `cache-training.csv`.
- `pagesearch/page-cache-artifacts/{method}-nav{nav}-native/page_cache_artifact.json` and `page_offsets.bin` hold page ranks aggregated through the verified partition mapping.
- Additionally nav10 has `.../{method}-nav10-native-240k/`, derived from the exact already-frozen full ranking. Its first150k IDs are byte-identical to the original list; no new searches were performed.

All six training runs used the same99,899 base samples, native L15/W6/use_ratio1, navigator search L16 and8 training threads. All selected150k/240k nodes have positive frequency. Metadata contains input, index, list and parent hashes, construction wall time/RSS. Training is a separate static build artifact; serving loads actual cache content and charges all process memory. When serving memL changes, the artifact remains trained at16 and the adapter discloses that difference.

## Verified resource points, not formal performance results

Each row used32 profile queries,512 common warmups, T8/CPU32–39/L100/W16/memL16/use_ratio1, detailed instrumentation. Memory includes cache maps, payloads, native state and loaded dependencies. Budget is measured, not enforced.

| Navigator / cached pages | Budget MiB | Starling peak KiB | Octopus peak KiB |
|---|---:|---:|---:|
| 1% / 20000 | 256 | 236664 | 236148 |
| 10% / 6000 | 256 | 246568 | 246868 |
| 10% / 60000 | 512 | 465524 | 466728 |
| 25% / 40000 | 512 | 496500 | 496328 |

All eight fit their provisional budget; final T1/T8/tune/test configurations require their own RSS and recall checks. Detailed probe throughput is excluded from rankings. Device/time drift affected contemporaneous old/new cache0 runs; use interleaved repeated final comparisons, never early-vs-late QPS ratios.

## Correctness evidence and limits

`PAGECACHE_FINAL_CORRECTNESS.json` binds the final binaries to both methods × T1/T8 × zero/mixed/all-hit tests (384 queries). Outputs match original cache0 bytewise, physical submissions equal successful completions, and logical requests equal misses plus hits. All-hit queries issue zero storage reads. Functional all/mixed fixtures deliberately use profile addresses; they are not benchmark cache training.

`NVME_DISTINCT_CORRECTNESS.json` covers the actual duplicate-ID regression across256 tune queries per method. All5120 emitted distances match direct FP64 recomputation and all outputs contain10 unique IDs. The earlier HDD20k-cache regression attempt was stopped because random cache initialization delayed verification; its incomplete logs are retained and replaced by these real NVMe checks, not interpreted as results.

The ordinary static reader cache passed independent source review in `../pipeann/CACHE_SOURCE_CROSS_REVIEW.md`. Scope is one immutable graph per reader lifetime, FP32 ordinary page search, static caching and a verified partition. It does not cover online updates, GPU/HBF execution, all possible node+page cache combinations, NAND sense counts or a universal dependency DAG. `nonempty_io_batches` remains logical native waves; the separate physical batch field counts batches with actual misses.
