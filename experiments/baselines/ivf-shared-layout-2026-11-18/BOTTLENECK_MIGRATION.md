# HBF changes the compute–read tradeoff: bounded first experiment

## Hypothesis

The useful claim is not that SSD search is always I/O-bound. SSD systems already exhibit routing and scan bottlenecks. Instead, a faster external memory tier can move the break-even point between spending more work/memory on candidate discrimination and fetching more raw vectors. Query shape, precision, candidate width, memory capacity and load can change the preferred operating point. Whether an online controller is useful or novel remains a separate question.

For the existing fixed-final-shortlist path, use `T_prefix(q,c)=P(q,c)+H(q,c)`: P is measured wall time through candidate readiness; H is model service for exactly those candidates. Routing, descriptors, raw GPU scoring, actual ingress and queueing are absent. This is not E2E. P includes ADC, selection, memory access and dispatch, not just GPU arithmetic. The dependency does not allow replacing the sum with max(P,H).

Within H, separate per-bank sense work and per-channel transfer work. A resource lower bound is the per-query maximum of these demands divided by their capacities; it is not a latency predictor. Event replay retains two slots/bank and32 outstanding pages/channel. The inherited model assumes unlimited downstream egress/staging and omits actual receiver costs. It is not calibrated HBF silicon or an SSD emulator.

## Executed experiment contract

Source `bottleneck_migration_screen.py`, remote output `/home/kexin/ivf-shared-layout-2026-11-18/bottleneck_migration_screen_v1/` on kexin-server. Reuses64 frozen exposed development query IDs and the prior three-repeat measured GPU candidate timings. Uses actual6B/R50k and8B/R20k selected positions, verifies route/cell ends,132-byte record/page crossing, result hashes and old full-page replay parity. No new GPU or raw-quality run. Input/source hashes are rechecked; all numerical work occurs remotely.

Seven predeclared model conditions: base(tR2.72us,24000B/us/channel); bandwidth×2,×0.5,×1/16 at fixedtR; sense latency×0.5,×2,×4 at fixed bandwidth.256banks,16channels,2slots and32credits/channel stay fixed. The slowed conditions are sensitivity parameters, not labeled SSD devices. Three producer-time factors1,0.5,0.25 are hypothetical stage acceleration, not measured hardware scaling.

Report per-query resource/stage dominance, paired config differences and descriptive query-level intervals. The selector choosing the faster6B/8B outcome perquery is hindsight-only and cannot keep both indices resident within8GB; it is not a deployable adaptive policy. Two independent encodings are not automatically a progressive code. Preserve current quality gates and distinguish sample quality from whole-development qualification.

## Decisions this experiment can and cannot support

It can show whether independently changing sense or bandwidth changes the conditional prefix bottleneck and the ranking of two existing configurations. It can falsify the idea that fewer reads always yield lower conditional latency. It cannot prove GPU ALU saturation, steady-state throughput, a real SSD-to-HBF transition, or the value of runtime switching.

Before a larger experiment, require a material configuration reversal or sensitivity. If present, the next causal measurement should separate GPU code scan/selection/dispatch and verify actual full-path overlap under matched resource budgets. For throughput, measure loaded service demand and interference; do not infer QPS from single-query stage medians. A dynamic design additionally needs an economical shared representation or explicitly charged switching, and must beat the best fixed configuration plus ordinary per-query adaptation on independent queries.

Primary precedent: RaBitQ-SSD §4.2 reports routing-heavy configurations; AppendixC.2 reports a high-recall FastScan bottleneck. Therefore bottleneck migration itself is not a novelty claim: https://arxiv.org/html/2610.02652 .

## Result status

Remote sensitivity completed with exit0 in42.1755s. All128 query/config address and original-service parity checks passed, source/input hashes rechecked. Aggregate artifact: `bottleneck_migration_summary.json`; raw perquery and candidate artifacts remain remote. SourceSHA92c181454c3f3597c760fc5250d985c8388d1073c2ddea9df4ff26860acff05d. Independent reviewer accepted the numerical model and interpretation boundaries.

| Model condition |6B P/H us|8B P/H us|8B minus6B conditional prefix us|Queries H>P,6B/8B|
|---|---:|---:|---:|---:|
|Base|714.384/238.493|787.409/151.004|−14.463|0/0|
|Bandwidth×2|714.384/238.255|787.409/150.877|−14.353|0/0|
|Bandwidth×0.5|714.384/422.158|787.409/253.974|−95.159|24/0|
|Bandwidth×1/16|714.384/3208.992|787.409/1879.285|−1256.681|64/61|
|Sense latency×0.5|714.384/211.079|787.409/126.987|−11.067|0/0|
|Sense latency×2|714.384/476.511|787.409/301.753|−101.732|34/0|
|Sense latency×4|714.384/952.851|787.409/603.333|−276.492|54/37|

Atbase,6B bank-sense lower bound mean238.170us is close to238.493us service; its channel-work lower bound mean200.392us is smaller. Doubling bandwidth barely changes H. HalvingtR moves toward channel/finite-resource constraints: H211.079us versus channel lower bound200.392us, not a pure bandwidth claim. Always compare bound components perquery before aggregating for exact bottleneck classification.

Atbase,8B pays73.025us more measured producer time but saves87.489us model H. Its14.463us prefix advantage has descriptive paired normal95 interval[−33.968,+5.042]us for8-minus6, crossingzero;33queries favor8B and31favor6B. Sample recall6B/8B=.965625/.9640625; both have58/64queries atrecall≥.9. No claim identical perquery outputs across precisions.

Hypothetically scaling the entire producer time by0.5, with H unchanged, makes H>P for34/64queries with6B and0/64with8B; scaling by0.25 gives54/64 and37/64. These are virtualstage interventions, not GPU clocks or ALU measurements.

### Joint device speed follow-up

The one-factor results reveal a second bottleneck inside HBF, motivating a **posthoc** analytical control: decrease tR and increase bandwidth by the same factor. Every finite event duration in the inherited homogeneous model scales inversely; no unscaled fixed delay is present. `bottleneck_joint_scaling.py` performs this calculation remotely and verifies four event replays (first frozenquery1956, bothcodes, speed2/4). Output `bottleneck_joint_scaling_summary.json`; complete/exit0. This is a model property, not a calibrated faster device.

|Joint modeled device speed|6B prefix us|8B prefix us|8B−6B pairedmean/normal95 us|6Bfasterqueries|
|---|---:|---:|---:|---:|
|2×|833.630|862.911|29.281 [12.591,45.970]|62/64|
|4×|774.007|825.160|51.153 [35.552,66.754]|62/64|

Thus **configuration ranking can reverse without dominant-stage reversal**: both configurations remain producer-dominated in these faster profiles. Mean break-even abstract H multiplier is0.834682, from73.025/87.489; this is not a bandwidth-only crossover because sense and transmission interact. Base hindsight perquery dual-index selection saves only11.384us versus the best fixed mean, and requires unavailable simultaneous encodings plus future outcomes; do not infer a large adaptive-controller opportunity from the ranking reversal.

Conclusion: the first experiment supports resource-dependent operating points and the need to distinguish sense, transport and producer. It does not establish onlineadaptation novelty or measured E2E benefit. No new GPU benchmark, physicalSSD comparison, hardware clock modification, fullcorpus rewrite or newquery exposure occurred in this task.
