# Official CAGRA resident-navigation control: independent test

The frozen control passes every independent-test recall and GPU-memory gate. This establishes a feasible fully resident compressed navigation control on LAION10M under4GiB; it is not a proof that its current supply/top-k implementation is globally strongest, and it is not an HBF hardware measurement.

## Frozen protocol and evidence

Remote cloudsys02 A6000 GPU1 only. Dataset10004480×512 FP32, raw squaredL2, official cuVS26.02 PQ128 degree64 CAGRA index. Search multi_cta,itop1024,width1,k1024; order by approximate distance then ID; refine only512 vectors with FP32 L2; return10. This task concerns residency allocation, so no BF16 conversion was introduced. Query ready-window B128; cache training0:4096, calibration4096:4608, independent test4608:8704. Three independent test repetitions; no parameters selected using test quality. Original vectors reside in prefaulted CPU RAM; no raw-vector GPU cache. A reused128MiB pinned vector staging buffer feeds the GPU.

Each search receives completed query inputs, then `Resources.sync()` completes the producer before its output is consumed. Search time is **host dispatch through resource completion**, not a CuPy GPU event. Other data-ready phases have a separate CUDA-event diagnostic pass. Complete endpoint latency includes safe synchronization, candidate sorting/checks, host gather, PCIe transfer, exact scoring, selection and output return. Validation-only CPU full1024 sorting audits are absent from the test timing; finite/valid-prefix checks and their scalar GPU synchronizations remain in test timing. These checks and synchronization are measurable overheads, not pure GPU computation.

Source SHA256 `85d70bec22cd9f7d3d84cbcc0d539a86f11878987d640a2998402f23e30cb292`. Calibration `sync-endpoint-validation-002` passed all gates before test. Official CAGRA may return UINT32_MAX+FLT_MAX padding when fewer than1024 results exist. Only that exact sentinel is accepted; at least512 valid distinct candidates and a valid distinct refinement prefix are mandatory. Two diagnostic queries had974/1015 valid candidates; neither required changing k,R or recall. Official contract: [cuVS26.02 multi-CTA output padding](https://github.com/NVIDIA/cuvs/blob/v26.02.00/cpp/src/neighbors/detail/cagra/search_multi_cta_kernel-inl.cuh#L418). Earlier failed runs and their sources remain preserved.

## Actual independent results

| Repeat | Strict ID recall@10 | Tie-aware valid distance fraction | Complete service time,4096 queries | Outer loop time |
|---|---:|---:|---:|---:|
|0|0.97104492|0.97172852|1523.246ms|1550.276ms|
|1|0.97121582|0.97189941|1522.962ms|1549.896ms|
|2|0.97124023|0.97192383|1524.618ms|1552.318ms|

Every repeat exceeds strict0.96. Tie-aware reporting does not replace that gate. It checks independently recomputed FP64 distances of returned IDs against the stored tenth-neighbor distance threshold; GT provenance remains exhaustive FP32 top100 followed by FP64 candidate rerank, with three wide-tie queries separately audited over the full corpus in FP64. It is not a claim of global FP64-ID-canonical GT for every query.

RMM peak4,031,687,168B; sampled physical algorithm peak4,062,183,424B; limit4,294,967,296B. Initial CUDA context385,679,360B is reported separately. RMM allocations have a hard cap; sampled physical counters do not prove absence of all non-RMM transient peaks. Service throughput2686.6–2689.5queries/s, amortized371.82–372.22µs/query; these are batched amortized costs, not single-query request latency.

For each4096-query pass, the main timing totals are search dispatch→resource completion280.32–280.38ms and CPU gather930.41–930.79ms. Candidate-ready elapsed totals363.51–365.00ms include query input, search, candidate ordering and validation. These nested totals must not be summed together.

The separate event pass reports queryH2D1.415ms, candidate ordering39.893ms, prefix gather7.514ms, rawH2D172.332ms, exact distance6.452ms, top-k9.580ms and answer gather9.164ms. Event intervals may include host launch gaps within their recorded interval; they are not hardware active-cycle counters. Do not subtract or sum the separate diagnostic pass into the primary service times as if it were a single synchronous breakdown. Actual raw-vector H2D is4GiB per pass:4096×512×2048B. It is not HBF page traffic.

## Physical page demand from actual candidate traces

The primary mapping matches native canonical graph records: candidate node `v` occupies4KiB page `v+1`. Every B128 window requests65536 vectors. Without any cache or request coalescing this is2097152 page references/pass, equivalent to8,589,934,592B if every reference becomes a physical page fetch. No HBF fetch was actually executed.

| Repeat | Sum of cold unique canonical pages per B128 | Canonical bytes if once/page/window | Unique pages across entire pass | Repeated unique-page demand across windows |
|---|---:|---:|---:|---:|
|0|2060364|8439250944|1516485|543879|
|1|2060267|8438853632|1516311|543956|
|2|2060364|8439250944|1516332|544032|

Per-window canonical unique counts range63995–64711 across repetitions. Whole-pass uniqueness describes potential reuse with unlimited retention; it is not achievable automatically under the fixed GPU budget. The implementation does not yet coalesce pages or retain a raw-page cache, so once/page/window bytes are a demand-based deduplicated supply scenario, not measured transfer bytes.

A distinct packed-raw layout stores two2048B vectors/page (`floor(v/2)`). It gives2053698–2053802 summed cold unique pages/pass, or8.41195–8.41237GB at4KiB granularity; whole-pass unique counts1401710–1401890 and repeated cross-window demand651912–651988. Packing halves record size but barely lowers cold per-window page count because nearby IDs are seldom requested together. This different layout must not be silently substituted for the canonical native mapping.

At theoretical decimal3TB/s, deduplicated canonical bytes alone impose a2.81295–2.81308ms/pass transfer floor; packed raw gives2.80398–2.80412ms. These are only bandwidth lower bounds. They exclude sense, bank queuing, dependency availability, host scheduling and overlap, and cannot serve as HBF endpoint estimates or evidence that HBF is faster than the measured host endpoint.

## Reproducibility and remaining limits

Remote authoritative directory:
`/home/kec23008/hbf-nav-residency-2026-12-03/native-control/sync-endpoint-test-002/`.
It contains `config.json`, `summary.json`, `events.json`, `rep{0,1,2}.timeline.json`, `rep{0,1,2}.{ids,dist,candidates}.npy`, and `physical_page_demand.json`. Each candidate array is4096×512. Large arrays remain remote. Local review copies: [summary](results/sync-endpoint-test-002/summary.json), [config](results/sync-endpoint-test-002/config.json), [events](results/sync-endpoint-test-002/events.json), [page demand](results/sync-endpoint-test-002/physical_page_demand.json).

Remaining limitations: no raw cache, no page-coalesced supply, CuPy argsort-based exact top-k, conservative input/output barriers, Python host gather and validation overhead. Thus the control proves capacity and recall feasibility, while these end-to-end costs remain implementation-specific. GPU/HBF overlap and bank/sense cost have not been measured or modeled here. Native compressed navigation eliminates HBF graph accesses in this control; HBF-facing demand is terminal raw-vector retrieval. Comparison to other allocations must use the same page mapping and distinguish algorithmic dependencies from this conservative host implementation.

The [checksummed artifact manifest](results/sync-endpoint-test-002/artifact_manifest.json) lists every authoritative remote raw result, byte size and SHA256 so it can be retrieved without guessing paths.
