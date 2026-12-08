# IVF frontier exposure and bank-hit causality

Source-only review; no new experiment. The user originally asks whether later frontiers can hit pages brought in earlier. The current IVF evidence has a materially different dependency graph from an HNSW expansion trace.

## What becomes known, and when

The implemented path is:

    routed IVF cells → native LUT/ADC → final exact approximate-score top-R
      → record/page/sector descriptors → modeled response completion
      → all-arrival exact raw scoring/top10

`ACTUAL8_ADAPTIVE_PRODUCER.md` validates tiled **prefix top-R** against prefix scores and final top-R against all routed codes. A prefix shortlist can change after later tiles. Its presence is not proof that those candidates will be requested by the final fixed-R search. Here “adaptive producer” chooses full/tiled workspace strategy; it is not result-adaptive raw refinement. The ordinary serving and descriptor implementation exposes final selected positions, then constructs masks (`DEVICE_DESCRIPTOR_FRONTEND.md`). It does not issue raw requests from every tile prefix.

For the current final-candidate sector model all masks are known before issuing requests. The opening cold-page command pays sense; remaining selected sectors of that page become eligible after the opening response and use its protected bank buffer. These are ordinary same-page request hits already included by `sector_response_model.py`, not a newly discovered ANN frontier. It asserts one sense per distinct admitted page. Page coalescing has already removed duplicate requests for all known consumers.

`SECTOR_RAW_CONSUMER.md` reserves the final192R sector payload until all-arrival exact scoring. Its physical fixture is outside the timer and its consumer does not feed a threshold back to choose another raw batch. There is no current measured raw-result→new-candidate→new-request feedback edge.

## Draining is not eviction, and GPU/GDDR residency is different

Finishing requested-sector output does not by itself prove that hardware erases a bank page. Its contents may remain until overwritten. Conversely, later GPU computation does not keep that page protected. A real later hit requires that the page tag still occupies a bank slot when the new request is serviced. Intervening same-bank fills and replacement—not elapsed GPU work alone—determine that fact.

The existing fixed-mask model releases its slot reservation after all requested responses are safely accepted, and does not model future unknown demand to that page. This is a model-evidence boundary: it neither establishes actual hardware tag residency after drain nor shows whether a later request hits or misses. Selected bytes retained in GPU/GDDR final storage are a different reuse path: if the later consumer needs those same bytes, an HBF access can be avoided by GPU/GDDR reuse. Newly needed sectors of the same4KiB page are not already on the GPU merely because selected sectors were drained. Full-page retention would change that accounting and must be charged.

## Which action changes which dependency?

| Action | What changes | What it does not establish |
|---|---|---|
| Shared page grouping | Number/identity of pages containing an unchanged candidate set; possible co-residency of later targets | Earlier knowledge of later candidates; protected residency until their use |
| Shared bank placement | Same-bank interference and which fills may overwrite useful pages | New prediction of candidate demand or a new computation dependency |
| Reordering known requests / ordinary page-drain scheduling | Issue order, protected-slot lifetime and overlap for already exposed masks | Advance knowledge of a genuinely result-dependent frontier |
| Prefetching tiled prefix candidates | Speculative raw readiness before final top-R | Free elimination of later misses: rejected candidates, bytes, slots and interference must be charged |
| Adaptive raw refinement | Exact scores or thresholds decide whether another batch is necessary | A property of the currently implemented fixed-R/all-arrival path; it changes selection/control and needs matched quality |

Prior review already includes FusionANNS/Recast-style refinement, page deduplication, implicit co-ordering, ordinary asynchronous request refill and bank placement. Calling a fixed-mask batch a “frontier” does not leave a new residual beyond that combination.

This conclusion is restricted to the present1B IVF path and its early tiered pilot, whose weak→strong→raw stages were still modeled as all-ready batches without bank-tag timing. It does not erase the separate historical SIFT1M HNSW causal-prefetch evidence or assert that such traces are absent across the whole project.

## What current artifacts prove—and the smallest missing evidence

The native prefix-check artifacts prove changing partial top-R states exist. Descriptor masks and the two-query response replay prove ordinary cold opening plus resident-sector service can be modeled. Neither artifact binds a prefix candidate's reveal time to a subsequent **actually issued** result-dependent raw request, intervening bank evictions and final critical-path delay. No current artifact demonstrates an unhandled future-frontier hit opportunity after the strongest compatible combination.

The minimum missing evidence is one same-query, same-policy chronological trace with: (1) each candidate/mask's first legal reveal event; (2) the exact score/threshold or prefix state causing a later request; (3) actual request identity and issue/response times; (4) per-bank resident page tags and overwrite events; (5) retained GPU sectors and ownership; and (6) final result/quality and completion dependency. If early demand is speculative, record candidates later rejected and every wasted byte/sense/slot. Apply the strongest ordinary coalescing, page draining/refill and retained-byte reuse to **that same trace**, before claiming any remaining causal stall.

One witness must show a demanded later sector is unavailable on GPU, its bank-page residency was avoidably lost, and a legal rule using only already revealed information preserves it without larger critical interference or uncharged memory. Otherwise there is no demonstrated mechanism beyond ordinary reuse/scheduling. This memo identifies missing causal evidence; it neither proves that the opportunity is absent nor authorizes a new adaptive-refinement experiment. A surviving stall would still need whole-query impact against the producer-dominated pipeline before becoming a system contribution.
