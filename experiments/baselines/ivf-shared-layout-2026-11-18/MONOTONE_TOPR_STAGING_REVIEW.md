# Fixed-R staging and page-reuse correction

The proposed correction is valid for the current stable-custom IVF trace. The earlier statement in `DESIGN_REVIEW_AFTER_CAPACITY.md` that staging must cover accumulated historical provisional records was incorrect and is now corrected. This conclusion uses source/contract reasoning only; no GPU context or experiment was launched.

Let S_t be the growing set of seen records, with immutable total key `(ADC score, routed input position)`, and fixed R. For an already seen x, the number of keys preceding x cannot decrease as S_t grows. If x leaves topR, its rank exceeds R forever. Conversely, every final topR record belongs to every provisional topR after it first appears. Thus retaining delivered records only while they remain eligible never discards a delivered final winner and needs at mostR records. The existing132R staging already covers that content bound.

An ordinary controller can implement membership refresh, discard evictees, suppress duplicate requests for retained records and reject stale completions. Issued work may still waste sense/transfer resources, but retaining all historic candidates is unnecessary. If raw exact distance is computed upon arrival for the fixed query, the controller may retain `(original ID, exact distance)` instead of the raw vector when no later consumer needs that vector; the computation and its interference must be charged.

## What the bound does not cover

- DMA destinations cannot be reused while an older transfer can still write them. Ignoring a stale completion is insufficient to prevent memory corruption. Bounded separate ingress buffers or completion-safe slot ownership, plus backpressure, must be implemented and charged.
- Full-page ingress,132-byte crossing-record assembly, membership/location metadata, output queues and any temporary old/new candidate arrays remain separate live allocations. The bound is not evidence that the present prototype has implemented such a controller.
- Increasing R, revising scores, deleting earlier competitors, changing the tie rule or requiring raw payload for another consumer can invalidate the simple eviction argument. Adding more immutable candidates alone does not invalidate it. A nonincreasing R preserves eviction safety.
- Independently choosing arbitrary equal-score ties by reselecting the entire prefix need not preserve membership monotonicity. The frozen custom selector has a fixed total order. A streaming cuVS merge that only sees prior winners plus the new chunk irrevocably drops evictees by construction, so the same retention bound holds for that algorithm's eventual output; it must not be confused with an independently reselected whole-prefix tie policy.
- Opportunistically retaining unseen records from fetched pages and retaining records for other queries are outside the current-query eligible-content bound. Those uses can create real cache tradeoffs, but need their own workload and accounting.

## Why broad cross-tile bank-buffer reuse is absent here

Each frozen route contains distinct cells. Inside each cell, code order and raw record order agree; the producer processes contiguous local-record intervals. Cells have page-aligned starts and separate padded extents. Therefore different chunks of one cell can share physical pages only at the cuts between their contiguous byte intervals. A record crossing a4KiB boundary must still fetch both pages, but it does not create arbitrary long-range repeated page use. Distinct cells do not share raw pages under this format.

Previously selected records that persist through many provisional sets need not trigger repeated raw reads: retain their delivered content or exact distance and suppress duplicates. Their repeated appearance in a topR trace is not evidence of repeated bank-buffer hits. After compact draining, that content is in host/GPU staging rather than a continuing bank-buffer obligation.

Co-reordering code and raw records within each cell preserves this locality property. An arbitrary cross-cell or noncontiguous raw placement can break it, as can a producer that revisits disjoint local ranks in an unrelated order. Multiple queries may share pages independently of these single-query facts. Such settings can reopen reuse questions, but are not established by the present contiguous single-query IVF trace.

## Remaining possible costs

The remaining ordinary-overlap tradeoff is speculative irreversible work, transfer/producer interference, bounded ingress/backpressure, controller latency and final useful records becoming ranked late. None is automatically a new mechanism. A replay must compare ordinary membership-aware bounded admission and compact early reranking before attributing residual latency to staging or bank-buffer retention. This corrects a specific claimed bottleneck; it is not a universal impossibility result for caching, dynamic scores or multi-query scheduling.

The independent baseline agent agrees with the monotone-rank proof and the distinction between retained records and ingress. The current `TILED_OVERLAP_PROTOCOL.md` already records the corrected bound and DMA caveats.
