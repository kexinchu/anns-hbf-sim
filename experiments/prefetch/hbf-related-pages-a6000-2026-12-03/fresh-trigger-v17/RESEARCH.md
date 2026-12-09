# Research and mechanism selection

Primary sources checked 2026-12-06.

1. [PipeANN, OSDI25](https://www.usenix.org/conference/osdi25/presentation/guo), [paper proceedings](https://www.usenix.org/system/files/osdi25_full_proceedings.pdf): asynchronous I/O/exploration, adapt pipeline width, bound both unfinished reads and read-but-unexplored candidates. It uses resident PQ distances; those rankings are not free in our full-vector-only design. Transfer: renew decisions with fresher information and limit speculation, rather than just fill credits from stale candidates.
2. [FlowANN, OSDI26](https://www.usenix.org/conference/osdi26/presentation/zhao): the official abstract describes discovery-to-expansion slack and deferred CPU edge fetches. This is evidence for an information-availability window, not proof our successor records have the same window. Our source vector and adjacency are co-packed and already present after scoring; fetching that adjacency again would do nothing. The target here is successor records, not source edges. Detailed mechanism claims limited to the abstract.
3. [FlashANNS preprint](https://arxiv.org/html/2507.10070v1): dependency-relaxed GPU/I/O execution and double buffering. It motivates measuring overlap at the implementation level; its reported SSD throughput cannot predict HBF latency or validate this heuristic. We do not claim asynchronous GPU prefetch as new.
4. [Feedback Directed Prefetching, HPCA07](https://users.ece.cmu.edu/~omutlu/pub/srinath_hpca07.pdf): accuracy, timeliness and pollution jointly determine value. Transfer: distinguish a prediction that later becomes demand from one ready early enough, and retain interference/notification costs. No claim that its stream-prefetch controller transfers unchanged to graph search.

## Why this attempt

v16's static gate acts on old committed scores; its deferred frontier starts after the64 selected parents (often rank65). Neither supplies fresh query-direction evidence. Use the best node from a just-finished mandatory exact-score batch, before full-wave merge. This costs a reduction, cached graph lookup, and host notification and may still be too late or too expensive.

First isolate transport from speculative computation: keep demand graph traversal identical. Compare immediate versus merge-start issue under the same trigger. Only consider early score/merge or adaptive budget later if actual reuse and remaining lead time justify it. No forced novelty claim; this is an integration/measurement hypothesis.

## Implementation follow-up
The [FlowANN artifact README](https://github.com/bass-research-group/FlowANN) identifies a GDRCopy low-latency GPU-to-CPU path. That reinforces checking notification overhead, but this run does not install or use GDRCopy. The tested mapped pinned signal path follows [NVIDIA mapped memory synchronization](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html); writes are consumed after a completion event and retain their measured cost.

FlashANNS section3.1 specifically uses one-step-stale candidates to overlap adjacent steps. Our v16 deferred-frontier failure is a reason not to assume that relaxation transfers: information age and branch usefulness must be tested for this graph, width64 and no-PQ design. The current transport-only trial instead uses new exact scores without altering the committed search order.
