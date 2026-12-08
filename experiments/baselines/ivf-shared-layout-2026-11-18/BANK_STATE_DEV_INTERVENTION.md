# Bank-state intervention: finite development result

The authorized CPU-only replay completed in3.91s on kexin-server, within120s/4GiB bounds. It read existing audited page artifacts for the already exposed64 queries and9 arms. No raw vectors, new query labels or GPU work were used. Source `bank_state_dev_screen.py` SHA `dd0d8596f75f200d789d23c4e4bd9390464e8833c69f4b1c32cd43cfa76d4b84`; complete SHA `4f65465389867486781756784bc0618d594a5138e97a5c7449f76dbf6c8ae091`.

## Legal and conditional state

OCP HBF v0.7.0 §5.3.1 specifies same-bank sense ordering, two page cache buffers, replacement of the first page by a third address, and service of cache hits when ordering permits. This supports a retained-until-overwrite sensitivity, but does not demonstrate actual product tag visibility at the host or measured retention across application boundaries. [Primary specification, pp56–57](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf#page=56).

Freeze the existing experimental query order. Complete a reference full8-subspace/R50k request batch, then use its resulting FIFO bank tags as the next query's initial state. All9 counterfactual arms clone that same state; only the reference arm determines the next prefix. The first query starts cold. This is a replay of recorded experimental order, **not evidence of natural application arrivals**.

Each bank has two FIFO tags, no hit promotion, lease or forced retention. An active response protects its tag until its full4096B transfer completes; a miss can replace only the oldest unprotected tag. Initial requested hits precede sorted misses, an ordinary scheduling policy available to all arms. The background is complete, so there is no invented queue backlog. Other resources remain256banks/16channels/32page credits per channel,2.72us sense and24,000B/us/channel. The cold alternative invalidates tags on retirement. GPU retained-payload caching is omitted equally; this cannot establish an advantage over a same-budget GPU-cache baseline.

## Result and falsification

All576 arm/query service times were **identical** between cold and retained-prefix state. Only query1637 had a resident-page hit: one hit in each of depth6/R20k,50k,100k and depth8/R50k,100k. Each saves one physical sense in the model but no completion time. Every other arm/query pair has zero initial hits.

Consequently, the mean per-query range of state-induced cost changes across actions is **0us**. Even free perfect tag knowledge cannot improve this replay's action-cost objective. A paid observable-state policy has no positive latency opportunity under this frozen intervention. The result kills this particular state-sensitive explanation; it does not prove absence of useful state effects under real loaded arrivals, correlated sessions or another query order. Such claims require their own actual trace, not invented busy-bank delays.

## Why nested R matters

For one fixed fullADC score order, candidate and physical-page sets are nested across R. With state-independent per-query quality admissibility and equal producer cost, the optimal legal schedule for a smaller feasible set can omit the extra work of a larger set. Thus bank state cannot create an intrinsic preference for the larger set solely through less work. A particular FIFO implementation may show scheduling anomalies, and measured producer times may fluctuate; neither establishes a new filtering mechanism.

Under an **aggregate** quality budget, state could still alter which queries receive larger R by changing their incremental cost. That is a legitimate ordinary state-aware allocation question, without requiring per-query order reversal. Here every cost is unchanged, so even that route has zero observed headroom. For a general nonzero intervention, the sum of per-query ranges of state-induced action cost shifts upper-bounds the possible objective improvement of the warm-optimal allocation over the cold-optimal allocation when their feasible quality set is identical. It is not an upper bound on gains over an arbitrarily weak learned baseline.

Before any independent test, freeze actual arrival/order provenance, state observability and feature cost, ordinary adaptive policy information, and quality constraints. Give ordinary adaptation the same observable state for a policy comparison; compare perfect state only as an information oracle. No new heldout access is justified by this zero-headroom development result alone.

Raw protocol, input hashes and576 per-arm rows remain at remote `resident6/bank_state_dev_v1/`; local `bank_state_dev_compact.json` contains the aggregate and hit-bearing rows. Tests included independently implemented legacy cold parity, manual hit/eviction cases, three actual cold-arm parity checks and nesting checks for every query/depth.
