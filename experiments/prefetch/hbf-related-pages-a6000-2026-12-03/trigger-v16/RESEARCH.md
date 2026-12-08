# Prefetch trigger research, 2026-12-06

## Closest mechanisms and transfer limits

1. [PipeANN, OSDI25](https://www.usenix.org/system/files/osdi25-guo.pdf): decouples issuing candidate reads from completion/exploration, dynamically controls width and missed-neighbor accumulation. It has in-memory PQ scores, unlike our full-record HBF baseline. The transferable idea is scheduling from current candidate evidence and bounding stale work, not blindly filling bandwidth. Our deferred-parent test is only a local adaptation, not a PipeANN implementation.
2. [FlowANN, OSDI26](https://www.usenix.org/conference/osdi26/presentation/zhao): discovery-to-expansion window allows asynchronous graph edge fetching. Here full vectors+neighbors arrive together and scored frontier records already have cached neighbors. Prefetching that same record again is useless. We instead use cached adjacency to predict unread neighbor pages, which retains uncertainty about which parents survive the next merge. Source: abstract; PDF access was intermittent, do not claim full implementation comparison.
3. [Starling](https://arxiv.org/html/2401.02116v2): block-local scoring, selective expansion and overlapped next reads; illustrates that using more fetched data requires controlling expansion, not just read throughput.
4. [MARGO](https://www.vldb.org/pvldb/vol18/p4337-zheng.pdf): static monotonic-path-aware graph layout. Query-time gating is a different control point, but weighted graph edges or locality alone are not a new idea.
5. [Feedback Directed Prefetching, HPCA07](https://users.ece.cmu.edu/~omutlu/pub/srinath_hpca07.pdf): feedback on accuracy, timeliness and pollution controls aggression. A future controller should count actual issued-and-ready demand reuse, not queued promotions, and not mistake frontier entry for latency savings.

## Mechanism choices

Existing offline probes showed only modest within-wave ranking improvement and strong cross-wave context signal. Global weighted ranking was already expensive in v12. First test one-block, no-extra-launch gating and one-block known-frontier lookahead, keeping the v15 ready-only batching schedule. The top10 gate is a hypothesis tied to requested answer size, not a proven safe or optimal boundary; it neither changes stopping nor uses future answer identities. No threshold scan.

Deferred-parent lookahead scores only pages whose addresses are known from cached records. It does not expand the parent or promise that it will later be expanded. Since width64 already consumes the best64 eligible parents, the remaining frontier may be low quality. This trial explicitly tests that limitation. It can be interpreted as limited speculative search beyond current width, so any future positive result needs a same-budget width increase baseline.

## Directions beyond these trials

- Transport-only prefetch: keep speculative pages invisible to search until mandatory demand; separates latency hiding from search trajectory changes. Must manage ready-page cache capacity and cancellation without introducing deadlock. Not implemented in this trial.
- Score-informed successor triggering: when a demand score batch produces a strong new candidate, fetch its neighbor pages before the end-of-wave merge. Requires a measured lightweight selector and careful duplicate/visibility accounting; potentially more useful than stale parents selected at wave start, but additional kernels can erase the gain.
- Query-dependent metadata ranking: page centroids/landmarks or compact summaries can score likely directions before HBF access, but introduce metadata capacity, accesses, build cost and a stronger HBM-index baseline. Do not silently treat exact unread vectors or future scores as free online information.
- Adapt budget to realized saved demand stalls and marginal GPU work, not target HBF bandwidth. B8 resource contention can make a B1 policy inappropriate.

Success criterion remains complete-search response latency at recall>=.95 in the same simulator, not proposal hit rate or a round-based arithmetic estimate.

## Most discriminating next trigger, if cheap rules fail

Trigger from newly scored mandatory candidates while the remainder of a demand wave is still in flight, instead of choosing speculative pages from stale/low-rank parents at wave start. The full node record is already cached after scoring, so candidate neighbor addresses can be obtained legally. Use a small partial top selection, exclude expanded/seen/current/inflight pages, issue only within existing speculative credits, and keep merge visibility rules. Do not declare nodes expanded until normal navigation. A partial high score is evidence, not a guarantee of surviving the final wave merge.

Must charge GPU selection, host notification, record-address extraction and extra merge/score occupancy; must not delay a ready demand batch merely to accumulate candidates. Test transport-only versus early scoring to separate hidden read latency from trajectory changes. Compare against a compatible wider-search baseline if early exploration wins. This is a proposed next experiment, not a measured result of v16.

PipeANN's increasing pipeline width later in search should not be confused with our top10 gate. Its PQ-based candidate pool and explored-record pipeline differ from our exact full-page scoring and width64 frontier expansion. The gate tests this workload's trace evidence of low-value late speculation; it is not a reproduction of PipeANN's adaptive width and should not be advertised as a generally correct phase policy.
