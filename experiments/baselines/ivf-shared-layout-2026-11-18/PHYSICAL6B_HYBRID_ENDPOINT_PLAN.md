# Matched physical6B hybrid endpoint: source and ABI audit plan

Source-only plan; no endpoint implementation, run or performance result. Compare original6B/R50k and physically co-rewritten geometry6B/R50k on the same exposed uniform64 development queries. Both use the same frozen book/IMI centers, quality/tie contract, GPU capacity, response assumptions and exact original-ID/integer-L2 top10. The trained131MB directory branch was negative and is not promoted.7B remains a separate stronger-precision companion after its build/quality gates.

## Existing pieces and concrete gaps

| Stage | Existing implementation/evidence | Required integration |
|---|---|---|
| CPU route | `resident6/audit_native_routing.py`, frozen audit: Faiss MIQ matches all2000 probe **sets**, zero ordered routes | Fast MIQ is the primary prospective serving router, pending actual ordered-route qualification on the existing2000 queries for6B/R50k and7B/R20k,R30k,R50k. Old ordered64 remains a functional isolation control. Time actual MIQ per request, not an old aggregate or cached route. |
| GPU producer | `ordinary_serving.py`, full resident actual6B files, custom exact selection | Load audited original or physical geometry paths; freeze per-arm budget/arena policy. No cached candidates or diagnostic CPU `positions()` in timed path. |
| GPU ordering/descriptors | `device_descriptor_frontend.py` orders custom less/tie segments and forms first-appearance pages,64B sectors and record references | Current code explicitly supports **R<=20000**; R50k requires a reviewed prefix-scan extension. `ceil(2R/256)=391` blocks exceeds current256-entry `block_prefix` kernel. Merely removing the assertion is incorrect. |
| Raw exact/top10 | `sector_raw_consumer.py`, `sector_raw_consumer_hierarchical.py` | Current constructor also capsR20k. After reviewed50k generalization, use existing exact uint8-distance/originalID64-bit key and hierarchical block-top10 union; preserve standard single-block reference as functional control, not outcome-selected winner. |
| Responses | Frozen sector response model and earlier2query fixture | No physical issuer, receiver, credit engine, response placement or HBF exists. Must use same-query measured descriptors with frozen modeled completion; fixture disk reads/upload are separately measured and excluded only when explicitly replaced by the response model. |

### Route ordering is a correctness gate

The historical route comes from two1024-centroid half-distance arrays, their1M sum table and `np.argpartition(...,316)[:317]`. Native MIQ's different order changes candidate routed indices and lower-index ADC ties, even when its317-cell set matches. Root and independent reviewers chose **fast MIQ as the primary prospective router**, after old64 physical parity and a separate four-configuration actual-native qualification on the existing2000-query development cohort. This gate covers6B/R50k plus7B/R20k,R30k,R50k with MIQ's actual ordered routes and exact final raw-ID ties; no inherited old-order quality. Retain old64 ordered-route parity solely as isolation evidence, not the primary slow timed baseline. Charge MIQ CPU scratch, packing/conversion and actual per-request wall time; persistently built routing index/startup and cache state are explicit. Do not sort MIQ into cached legacy order or reuse old descriptors/response models without matching new candidates/order.

## Allocation order and ABI

Before constructing `OrdinaryServing` and its reusable selection arena:

1. Instantiate the actual6GB-code producer with existing8MiB gmeta, centers/book/LUT/input state and8MiB driver reserve; retain actual allocation ledger.
2. Replace132R raw payload with192R worst-case sector payload, retaining8R exact keys and4R indices: **204R bytes =10,200,000B atR50k**, plus96B consumer outputs/error. The old132R allocation is freed, not counted simultaneously. Reserve any future receiver/status arrays explicitly;204R is not total endpoint memory.
3. Allocate frontend persistent outputs **81R+1296B =4,051,296B** (page/mask pairs,3R sector addresses, offsets, counts, protected record positions/references/byte offsets and317 raw bases). Include pinned host317-offset staging1268B separately. Existing CPU `frontend.prepare(cells)` is legal route metadata, not selected IDs; time its packing/upload.
4. Reserve actual route-side GPU arrays if any are introduced; the minimal CPU-route path needs no full GPU raw-offset table, only already-counted317 rawbase values. Do not call the host offsets array a free GPU directory.
5. Then size the ordinary arena from the actual remaining memory and bind full/tiled capacity. Descriptor scratch aliases **dead** candidate-score storage after selection; atR50k it needs52R+4ceil(2R/256) bytes before any extension-specific temporary/alignment. Verify enough arena and protected selected-output separation. The prefix extension can use a512-entry one-block scan for391 block totals, but its source/launch ABI and limits need independent tests before implementation acceptance.
6. Hierarchical consumer uses196 blocks and1960 local top10 keys (15,680B) aliased only after frontend expanded-page scratch is dead. Persistent assembly references, positions and exact keys must survive. End-to-end execution is single-flight until an explicit multi-query buffer design is implemented.

The old144R producer and2query R20k interface timings cannot stand in for this204R+frontend50k allocation policy. Re-measure both arms with the same buffers allocated before their arenas; record full/tiled paths, actual device free/pool counts, CPU/pinned memory and startup versus steady-state costs. Any OOM is preserved, not silently repaired with a different budget.

### Descriptor correctness for physical geometry

Use GPU selected indices directly. Full custom topR output consists of two individually ordered groups (strictly lower, then threshold ties); existing `order_positions` merges them on GPU. Tiled custom output is already routed-position ordered. `positions()` D2H+NumPy sort is diagnostic only and must remain outside timings.

Within every routed cell, ordered positions imply increasing raw record addresses. Distinct cells occupy disjoint page-aligned extents in each file, so adjacent-page dedup remains valid even though route order is not numerical cell order. Geometry preserves these extents. Every4B-aligned132B record touches exactly three64B sectors and at most two4096B pages. The `(file<<50)+byte_offset` namespace and page first-appearance order stay intact; neither global dense-slot `%256` nor cross-file pointer arithmetic is valid. Compare GPU pages/masks/order/reference reconstruction to each arm's exact64 CPU audit, including actual boundary-tie changes and top10.

## Measurement and model composition

One measured pass for each arm/query begins with the actual CPU query available, before coarse routing. Measure wall-clock route→metadata packing→GPU ADC/selection→GPU ordering/descriptors as a **single prefix** and retain phase diagnostics. A CUDA event interval alone omits CPU routing unless intentionally spanning host gaps; report wall and device scopes separately. Precompile, code loading and warmup are explicit exclusions, not steady-state per-query work. Counterbalanced arm/query/pass schedules and a declared cache regime prevent repeated-one-query L2 residency from masquerading as DRAM behavior.

After prefix completion, diagnostic descriptor export and CPU fixture generation read the correct arm's physical raw pages/sectors. Record their host I/O, CPU assembly and H2D upload time/bytes separately. Upload payload into the preallocated sector store, then measure the actual GPU exact-distance+hierarchical top10 consumer in that **same pass**. No host candidate sorting, topR, distance or top10 substitutes its timed GPU work. Diagnostic correctness checks and disk fixture writes stay outside the timer and their inter-request gaps are disclosed; this is not sustained-throughput evidence.

For each `(arm,qid,pass)`, bind query/route/candidate order/page/mask/sector-address hashes and compute remotely:

`conditional_serial_us = measured_actual_prefix_wall_us + modeled_final_sector_ready_us + measured_same_pass_consumer_wall_us`.

The response model starts only when that pass's descriptors are ready. It must consume that pass's descriptor order and masks, not an unrelated CPU trace or median. Retain every pass; summarize paired query-level differences across64 query units with descriptive intervals. Never sum independently selected medians, mix old2query/16query/64query artifacts, or label this sum measured E2E.

Keep full-page response and selective-sector models separate with their frozen tR,bank/channel count,issue interval,credits,queue/buffer assumptions. Consumer needs a compact sector store. If full4096B output is modeled, the cost/location of filtering unwanted bytes before192R storage must be explicit: full-page PCIe/GDDR materialization is not automatically free and does not fit a192R store. Any additional64KiB endpoint SRAM is a charged hypothetical endpoint resource, not an implemented GPU allocation. Report model ingress/service/compaction assumptions and resource bottlenecks; do not fabricate a free issuer or receiver. The fixture PCIe upload is replaced only by the stated modeled response path, never added to a direct-HBF model as if an independent mandatory transfer. Also preserve a separately measured host-staging endpoint if desired, clearly a different physical path.

No overlap benefit is inferred: the initial composition is serial and post-descriptor response dependency is honored. Future overlap requires real readiness/receiver scheduling evidence. Result validity is limited to the exposed64 development cohort; independent fresh quality/generalization still requires root's historical query-exposure audit and frozen configuration. Physical parity, equal-budget measured components and a positive conditional sum would establish an executable strong baseline, not novelty or an OSDI7/10 design by themselves.

## Next reviewable implementation unit

First implement and independently test the **R50k frontend/consumer extension only** with actual decoded addresses and exact-prefix boundaries; freeze source after correctness. Then prepare a single driver allocating204R+frontend before the arena and recomputing real ordered CPU routes. Actualphysical parity/audit certificates are prerequisites. Root must authorize the finite64 measurement/replay protocol before running. Do not bundle7B quality search, trained-directory resurrection or new queries into this unit.
