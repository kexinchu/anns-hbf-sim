# IVF / GPU trace audit, 2026-11-18

## Finding

The strongest currently audited **fixed-candidate BIGANN-1B page trace** shows a large page amplification but almost no additional fixed-layout scheduling or transfer-only service opportunity in its HBF model. Its critical service is the hottest bank's sense work. This does **not** establish that sense limits measured end-to-end throughput: native GPU candidate production is separately much longer, and there is no matched integrated HBF/GPU throughput measurement. Nor does it establish that the strongest compatible compression/filter/cache/asynchronous system has been exhausted.

The existing bank-buffer/tiled-capacity mechanism is unsupported. Ordinary co-ordering, packing, page deduplication, bounded staging and independent-query batching must be baselines. No controller redesign follows from these traces. The appropriate remaining task is a matched full-system measurement with causal producer/consumer records; a new controller is not an evidence acquisition requirement.

## Evidence provenance and new work

Read `ivf-shared-layout-2026-11-18/PROTOCOL.md`, `CURRENT_RUN.md`, native quality/timing summaries, geometry and bank audits, T2I native batch results, nested bank-training results, causal-trace audit and previous independent review. Historical pending labels in CURRENT_RUN are superseded by its latest entries. Latest local checkpoint says full physical 1B geometry rewrite is terminal/PASS, but its independent physical certificate is pending and native physical-layout parity/performance has not run. This report does not turn rewrite completion into native system validation.

New work: `ivf_audit_remote.py` ran read-only on the existing kexin-server CPU through the existing SSH tunnel. No GPU work, new queries, model training or index rewriting was launched. The script verifies eight inputs against the frozen bank evaluation manifest, checks every evaluated query's ordered-page and ordered-sector-mask digest against its journal, and reproduces **every** old geometrystripe full-page service result. Raw output and complete hashes are in `ivf_audit_result.json`; stderr is in `ivf_audit_run.log`.

Authoritative remote trace: `/home/kexin/ivf-shared-layout-2026-11-18/resident6/geometry_native1917_v1/adapter/`.

| File | Schema / semantics |
|---|---|
| `query_ids.u32` | Query ID for each CSR row |
| `query_offsets.u64` | CSR start/end into page and mask arrays |
| `coorder_pages.u64` | Actual native-selected candidate pages in proposed geometry/co-order address space; file namespace bit at 2^38, lower 38 bits local page |
| `coorder_masks.u64` | One bit per required 64-byte sector in the 4 KiB page |
| `queries.jsonl` | Per-query provenance, hashes and audit metadata |

Rows 0–1916 are training; rows 1917–1980 are the fixed **already-exposed development64** cohort. This is a real native-selected candidate trace, but its new raw-address geometry is a virtual physical mapping for this replay. It has no arrival timestamps or causal GPU-to-device release times. SHA-256 verification establishes provenance, not that an exposed cohort is a fresh test.

Native producer source files for this cohort are under `resident6/ordinary_serving_sample64_6_custom_v1/q{qid}_pass{0,1,2}.npz`, with `results.json`. Original representation is 6 B PQ, R=50,000. Mean exact raw recall@10 in development64 is .965625, fraction of queries with recall at least .9 is .90625. Co-ordering changes boundary-tie candidates for four queries but leaves all64 final top10 IDs unchanged. An independent1024-query native quality audit reports recall .9615234375 and fraction at least .9 .900390625 for 6 B/R50k; that qualification does not make the selected geometry experiment an independent test.

The declared **empirical point gate** is mean strict-ID recall at least .95 and at least90% of queries individually reaching .9. Six-byte/R50k passes the complete2000 validation at .95875/.9005 and the later native1024 confirmation at .9615234/.9003906. This is a narrow point pass, not a confidence-bound population guarantee; the validation fraction Wilson95 interval is [.88660,.91286]. Four-byte/R200k also passes and is a mandatory compatible precision comparator. Four-byte/R60k and6 B/R20k fail the joint gate and their attractive earlier timings are not matched-quality wins. Eight-byte/R20k passes the2000 native/CPU validation at .9591/.901, but has no fresh8 B confirmation in the inspected artifacts. References: `resident6/SCREEN_BOUNDARY.md`, `native_confirmation_root_quality_summary.json`, latest `CURRENT_RUN.md` (later confirmation supersedes older pending labels).

## Model contract

The SHA-bound `legacy_simulate.py` uses 256 banks, 16 channels, tR=2.72 us, 24,000 B/us/channel, 4 KiB pages, two bank page slots and 32 outstanding **page requests** per channel. Sense is serial per bank, transmission serial per channel, and a slot remains occupied until its transfer completes. Sense of another page can overlap a previous page's transmission when a slot is free. All final candidate pages are available at time zero; downstream staging is unlimited. The model deduplicates page reads, starts cold, and contains no measured GPU, command issue/AXI transaction-credit, ECC, refresh, thermal or power model.

These parameters are the existing experiment's assumptions, **not independently established specifications of a manufactured HBF device**. In particular, 32 page credits cannot be substituted for 32 64-byte AXI IDs. Exact-sector replay below is valid for one query, whose mask is exact. The legacy simulator's multiquery partial-byte merging is not exact mask OR; this audit deliberately uses full-page transfer for batch timing.

For fixed per-bank work **and full-page output**, a necessary completion bound is:

`max(max_bank_page_count * tR + one_page_transfer, tR + max_channel_bytes / channel_rate)`.

This bound applies to the specified cold all-ready fixed-page/fixed-bank **full-page-output** model. It does not apply unchanged to sector output. It is neither a layout-independent bound nor a bound for an algorithm that changes candidates, page membership, caching or information release.

## Recomputed single-query results

All values below are means over the same64 rows.

| Quantity / controlled counterfactual | Result |
|---|---:|
| Unique pages = senses | 14,330.25 |
| Useful selected raw-vector bytes | 6,400,000 B |
| Selected vector+ID record bytes | 6,600,000 B |
| Full-page transfer | 58,696,704 B |
| Exact 64-byte-sector transfer | 8,849,342 B |
| Full-page amplification vs raw vector payload | 9.17136× |
| Sector amplification vs raw vector payload | 1.38271× |
| Aggregate useful raw payload / sensed bytes | 10.9035% |
| Hottest bank pages | 71.3125 |
| Total sense work / 256 banks | 152.258906 us |
| Hottest-bank sense work | 193.970000 us |
| Hottest-channel full-page transfer work | 158.624000 us |
| Ordinary full-page model | 194.213000 us |
| Exact-sector transfer, same senses/pages/banks | 193.982042 us |
| Infinite channel bandwidth, same senses | 193.970000 us |
| Zero sense latency, same full-page transfer | 158.624000 us |
| Fixed-layout, full-page-output resource bound | 194.140667 us |
| Remaining gap to that bound | 0.072333 us |

Interpretation:

* **Sense supply and bank imbalance are coupled here.** The service follows max-bank sense work rather than average sense work. The average per-query ratio of hottest bank load to average bank load is 1.279565. Erasing sense cost changes the bottleneck to transfers; its difference cannot be added to a separate bank-balancing gain.
* **Poor page utilization is a real structural cost**, because 6.4 MB of requested vector payload induces 58.7 MB of sensed pages. Transmitting only useful sectors saves bytes but almost no modeled service, since it does not reduce those senses. Reducing the number of necessary pages is a different intervention.
* **Ordinary scheduling has almost no remaining service gap for this exact workload contract.** 0.072 us is the fixed-layout bound gap; it does not forbid better placement or batching. Zero sense and infinite-channel arms are resource-removal counterfactuals, not implementable policies.
* **GPU dependency is absent from this trace.** It cannot answer when final candidates became available, whether raw prefetch was legal earlier, or how GPU compute and raw I/O compete for resources.

## Strong ordinary baseline already changes the answer

The audited old-ID layout uses18,272.390625 pages and238.493 us modeled service. Actual geometry plus code/raw co-order uses14,330.25 pages and194.213 us. This is an ordinary layout improvement of3,942.140625 fewer pages and44.28 us service, before proposing a controller. Its source summary is `geometry_native1917_fixed64_summary.json`.

The subsequent capacity-matched learned bank directory gives199.086 us, worse than geometry stripe194.213 us. A selected compact/XOR family does not beat stripe on this cohort. The file-local address namespace matters: substituting a dense directory index modulo256 can manufacture a different bank layout. These mapping results preserve page sets; they are not evidence that no other layout could reduce the hottest-bank load.

Generalizing that negative mapper result would also be wrong. On T2I, a larger ordinary training-query bank mapper improves same-source heldout mean service from21.421 us to20.024625 us at126,976 training queries (6.5187%), while pages remain unchanged and p95 does not improve. The public exposed cohort gives7.4409%. See `BANK_NESTED_SCALE_RESULTS.md`. This is positive ordinary mapping evidence, not a new runtime mechanism or end-to-end gain.

## Cache and interquery reuse check

New full-page LRU replay uses the frozen64 file order, starts empty and charges4,096 B payload plus an assumed32 B metadata per entry. This is a conventional host-cache accounting experiment, not an HBF bank-buffer implementation or measured cache allocator.

| Budget | Entries | Hits / 917,136 requests |
|---|---:|---:|
| 2 MiB | 508 | 0 |
| 8 MiB | 2,032 | 0 |
| 32 MiB | 8,128 | 117 (0.01276%) |

Every within-query page is already deduplicated, so this all-ready trace has no repeated sense of the same page within a query. Across all64 queries, there are901,548 distinct pages versus917,136 page incidents: even unlimited lifetime with full future knowledge could eliminate at most15,588 duplicate incidences in this finite sequence (1.69964%). That ceiling concerns duplicate reads only; it does not bound bank-balancing benefits, cache value on a different distribution, or alternate candidate policies. The sequence is not a production arrival trace, so these numbers do not establish production hit rates.

Batch replay in `ivf_audit_result.json` additionally reports full-page service, per-query amortized service, hottest-bank work, hottest-channel work and fixed-layout bounds for all-ready batches1/8/32/64. It represents ordinary cross-query work pooling and deduplication. It charges neither batch-formation latency nor native batch production nor GPU result consumption; its reciprocal is not a deployable QPS measurement.

| All-ready batch | Mean batch service | Amortized service / query |
|---|---:|---:|
| 1 | 194.213 us | 194.213 us |
| 8 | 1,328.804 us | 166.1005 us |
| 32 | 5,014.053 us | 156.6892 us |
| 64 | 9,905.685 us | 154.7763 us |

Thus independent-query pooling already reduces much of the single-query bank tail through an ordinary policy, even though duplicate-page reuse is small. These values deliberately expose the distinction between single-query completion and throughput-oriented work amortization. AtB64 the hottest bank contributes9,870.88 us versus9,578.9475 us balanced sense work and9,634.6453 us hottest-channel work; transfer and sense resource demands become close. Reordering/arrival admission cannot be credited this ideal batch result without paying waiting, cache/staging capacity and native batch costs.

## GPU production is an essential competing cost

`ordinary_paired_custom64_prefix_summary.json` measures ordinary-serving dynamic setup through candidate readiness, retaining three passes per query. Mean of the per-query medians is714.383953 us for6 B/R50k and787.409136 us for8 B/R20k. The8 B path reduces old-layout modeled raw service from238.493 to151.004333 us but has a slower producer. The matched conditional serial result improves by only about14.46 us on average and its descriptive interval crosses zero. A compression choice cannot be ranked by raw-page counts alone.

These producer intervals exclude actual coarse routing, external frontend work, raw fetch/rerank and live queueing; CUDA event intervals can include dispatch gaps. They are actual native timings of a stage, not GPU kernel lower bounds or HBF/GPU system measurements. The6 B producer timing above belongs to the ordinary source layout; do not silently combine it with virtual geometry's194.213 us as measured geometry system latency.

**Full compressed-corpus GPU residency does exist.** `gpu_full_resident_v6.py` scans the actual1B code array (4 GB/6 GB), rather than query-local prepacked codes, and includes route/query H2D, GPU metadata, LUT, ADC and exact radix topR. The predeclared16-query quality-qualified4 B/R200k versus6 B/R50k screen reports actual GPU production plus modeled raw service878.734 versus732.969 us; GPU cost increases29.072 us while modeled HBF decreases407.812→232.975 us. This is comparable within its declared precision-family phase screen. It excludes coarse routing, host packing and raw scoring, uses prepared-graph timing, and is not comparable as an ordinary-serving full-system QPS result. It does not mean all128 GB raw vectors fit on that GPU or provide a quality-qualified all-GPU no-rerank alternative. A complete end-to-end GPU-resident compressed-search comparator must still be measured at the same output-quality and total-memory constraint; the inspected files do not establish one.

Compatible cuVS arbitrary-ADC-tie controls were audited for actual output recall on this64-query cohort, but are slower on62/64 queries for each precision. Their mean producer times are935.714/1003.388 us. That proves only a finite implementation comparison. It does not exhaust Fast-MIQ/coarse routing, every quality-qualified compression/filter, dense versus sparse raw scoring, or persistent/streamed GPU scheduling. A7 B codec pilot and synthetic R50k raw-consumer correctness tests are not native quality/performance baselines. Earlier full-resident6 B V1–V4 runs were invalid due to centroid-owner lifetime corruption; V6 is the corrected authoritative version.

T2I independently illustrates the same accounting issue. `T2I_NATIVE_BATCH_BANK_PHASES.md` reports native producer mean wall866.829/5443.874/21486.879 us at B1/B32/B128 for p256,R1024. Modeled geometry-stripe raw batch service is21.915/330.446/1150.397 us. Larger batch amortizes production differently, and learned mapping can regress atB128. The documented conditional serial producer+raw service packing gain is only0.035–0.452%; it excludes raw scoring/control and actual overlap. High GPU occupancy or lower device service alone cannot substitute for quality-qualified QPS under a latency target.

## What is missing before throughput attribution or a new design

There is no strongest-compatible **joint** baseline result containing matched quality, corpus, HBM/DRAM/SRAM, physical layout, cache, routing, candidate generation, issue pipeline and raw rerank. The available artifacts qualify pieces, not their full composition. Existing BIGANN NVMe QPS/p99 from the earlier `bigann1b-residency` prototype does not close this gap: it is a different state of the system and its HBF estimate uses a sense-then-transfer barrier. It must not be promoted to the current best HBF/GPU comparator.

A finite discriminating measurement should first establish:

1. An audited native physical-layout baseline, fixed representation/quality and complete memory budget. Compare ordinary geometry stripe, ordinary trained mapper where it actually helps, and original packed layout; retain full versus sector transport as interface assumptions.
2. A timestamped per-query causal record: arrival, route completion, candidate/payload request readiness, submit/accept, device completion, GPU raw-score completion and final result. Record streams, buffers, issue credits, cancellations and staging ownership. The existing RaBitQ ordinal trace does not contain this information: kind2 is pre-submit staging, not irreversible sense; its score heap events change under rescheduling.
3. Ordinary eager issue plus bounded asynchronous staging, page deduplication and batch/admission policies. Sweep offered load and batch size with p99 deadlines, then measure GPU busy intervals and HBF/model idle causes under the same arrivals. Controller changes are unnecessary for collecting the host-side causal evidence.
4. Paired interventions on one trace/system: preserve everything except sense rate, bank placement, transfer granularity or GPU production. Report observed versus modeled critical path and interactions, not additive percentages from separate workloads.

Stop the proposed fixed-ready bank-buffer/scheduling mechanism now unless it supplies a new same-budget counterexample; the present evidence does not. Keep the broader question open only as an evidence gap: neither a positive OSDI/VLDB design nor a proof that HBF+ANNS cannot support a paper follows from these traces. A useful explanation and applicability boundary may survive even when a new controller does not.

