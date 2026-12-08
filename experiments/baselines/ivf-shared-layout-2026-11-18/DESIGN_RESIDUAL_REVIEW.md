# HBF + IVF: residual and contribution review

## Current judgment

The current evidence supports a reproducible measurement result and a small generalizing layout improvement. It does not yet identify an OSDI-level new system mechanism. No candidate in this review is assigned a7/10 score merely because that is the desired outcome. A failed static-layout design does not invalidate the underlying question; the oracle bounds and applicability boundaries remain useful evidence.

## Strongest compatible combination

The reference should combine: a recall-qualified resident quantizer whenever the memory budget permits; deferred or compact ID mapping; optimized GPU coarse/PQ/top-k kernels; contiguous or geometric raw packing; merging all already-ready addresses by page; bounded asynchronous page admission with priority and issue-time threshold rechecks; validation-tuned pipeline width and feedback-paced refill; and ordinary host buffering where its charged budget permits. When strong codes do not fit, add selected-list full-code streaming and split-code sparse refinement to the access-path alternatives. If near-HBF compute is assumed for the proposal, grant the reference the corresponding HAVEN-style raw reranking capability.

These components cover the major advertised ideas separately: [RaBitQ-SSD](https://arxiv.org/html/2610.02652) supplies split representations and asynchronous refinement; [FusionANNS](https://www.usenix.org/system/files/fast25-tian-bing.pdf) supplies geometric raw grouping and page deduplication; [PipeANN](https://www.usenix.org/system/files/osdi25-guo.pdf) supplies adaptive pipeline width and feedback-paced admission; [HAVEN](https://arxiv.org/html/2603.01175) supplies HBF-resident raw data and near-storage reranking. Faiss already provides disk-backed inverted lists and GPU ID-placement options. These are compatibility baselines, not a claim that one published implementation already integrates every component on HBF.

## Four different remaining questions

| Question | What the evidence says | What it does not establish |
|---|---|---|
| Bank-buffer reuse | The fixed-ready rerank screen merges all candidate addresses by page and reads each page once. Packing gains reduce first senses and bank imbalance. | It does not demonstrate later-frontier cache hits or a replacement-policy opportunity. |
| First-sense and bank placement | Test-informed shared layouts and bank maps leave substantial feasible improvement over geometric placement. The layout remains shared and single-copy. | The witness is not globally optimal; its knowledge of held-out candidate sets is unavailable to a deployed layout learner. |
| Code capacity | Stronger quantization can greatly reduce raw rerank demand, changing the available HBF benefit. | A1B/8GB narrative must include real code/factor/centroid/workspace budgets and permit implicit/deferred IDs. Small-data demand cannot be combined with unrelated billion-scale list sizes. |
| Producer and control cost | GPU/CPU candidate production can dominate the few-microsecond HBF stage. Native RaBitQ shows the expected width-versus-pruning tradeoff. | A fixed-QD U-shaped curve does not defeat adaptive admission; host decisions cannot be assumed free at1–2.72us sense times. |

Normal IVF routing reveals the selected lists before raw reranking. A sequentially released synthetic shortlist is not an address-discovery dependency. Progressive exact feedback can change which known addresses are worth admitting, but a strong full-ready prefix-scoring baseline may remove much of that dependency. This distinction must be preserved in the system model.

## What the two-corpus layout study actually establishes

Deep10M learned local query rotation reduced compact-raw page demand modestly and improved modeled single-query service by0.249us over ordinary geometry; with stronger PQ24 the improvement fell to0.070us. The proposed score-difference metric did not beat the unscaled local-rotation control. The resulting learned layout recovered only roughly2.1%–2.8% of the modeled oracle improvement interval.

T2I uses an independent32768-query learning source and unseen public validation/test queries. With striped banks, the frozen primary nprobe256/R1024 query metric reduced CPU-candidate test service from21.91483 to21.61335us. A subsequent train-only bank control passed validation and independent test: ordinary geometry itself improves to20.91918us and the candidate to20.60640us. The current incremental gain over the stronger baseline is0.31278us; the companion gain is0.73710us over31.78263us. Bank learning therefore supplies a real generalizing benefit, but almost equally to ordinary geometry and learned packing. It reduces bank imbalance, not repeated senses. The primary candidate recovers1.957%–2.507% of the oracle improvement over that stronger bank baseline. The local-rotation ablation beat the selected metric under striped banks on the primary test; the selection was retained rather than retuned. All these are fixed-ready service-model results for compact raw formats, not measured HBF end-to-end speedups.

The measured native T2I GPU single-query producer time at the primary setting is approximately860.6us. Adding20.9us modeled HBF service makes a0.313us incremental layout gain only about0.036% of that illustrative serial envelope; it is not an integrated-platform measurement. This prevents presenting a small downstream gain as a large end-to-end system improvement.

## Concrete counterexample gate

No uncovered concrete counterexample has passed yet. The one unresolved system question worth retaining is whether real code-refinement and raw-admission feedback, under the same finite HBM staging budget and bank resources, forces a tradeoff that tuned full-code streaming, split refinement and ordinary adaptive admission cannot handle. It becomes a candidate only after observing such a case on one replayable workload with matched recall, query outputs, representations and resource budget.

The discriminating evidence is not another layout-only win: record page readiness, issue time, completion time, current threshold, decisions reversed by later exact results, wasted issued bytes and controller runtime. Compare fully scored ready-set scheduling, sparse split-code refinement, bulk code-list streaming, a density-based switch, and progress/waste-based pipeline admission. If those controls remove the residual, do not rename the access-path switch as a new architecture.

## Contributions to preserve even without a winning mechanism

1. Explanatory: show why large miss/hit differences fail to translate into equivalent ANNS latency gains, separating first senses, repeated senses, dependency rounds and producer cost.
2. Measurement: maintain source-pinned native baselines, independent training/validation/test splits, explicit oracle legal actions, proper raw padding and queue semantics, and actual GPU candidate outputs. The native-answer audit shows that strict-ID metrics can reverse queue-depth quality ordering because of exact duplicate ties.
3. Applicability: characterize when layout learning helps modestly, when stronger quantization removes its value, and where memory capacity genuinely changes the best access path. These are separate from claiming a deployable system has attained the oracle.

A coherent explanatory contribution would still need broad enough workload and hardware evidence, and a compelling non-obvious thesis. The current artifacts are evidence toward that possibility, not a paper-acceptance claim. The main system-design goal remains open.
