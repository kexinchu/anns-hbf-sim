# Eight frozen two-query development pairs

The authorized CPU replay completed in7.81s,97,356KiB peak RSS, exit0. All development fast paths were checked against full event replay. No quality labels, raw vectors, new GPU work or heldout inputs were accessed. The eight pairs were fixed before outcomes: backgrounds0,5,15,21,32,38,48,53; targets10,26,43,58,73,89,104,120.

Two pairs have unfinished background work when target raw requests become ready. The other six show no state penalty beyond floating-point roundoff. Retained-tag intersections are zero for all pairs; this effect is queue contention rather than cache hits.

| Background → target | Extra target latency atR20k | AtR50k | AtR100k |
|---|---:|---:|---:|
|5→26|142.464us|130.601us|119.572us|
|38→89|0.886us|7.923us|approximately0us|
|Other six pairs|0|0|0|

These differences compare target completion measured from its own GPU start under burst versus idle. Application arrival and GPU-queue waiting are separately preserved in full rows; neither is silently free. The first busy pair has approximately7,000–7,500 queued pages and416–511 admitted pages at target raw readiness. The second has38–106 queued and21–64 admitted. The maximum additional background completion delay caused by a target is3.104us.

Mean state penalties forR20/50/100k are17.919/17.315/14.946us. The mean per-query range of state-induced action-cost changes is3.852us. It characterizes how much this intervention changes relative action costs, not achieved adaptive-policy gain. All three action costs remain ordered20k<50k<100k in these pairs; quality admissibility has deliberately not been joined. This loaded result prevents extending the earlier quiescent zero result to all bank states. It does not establish a new filtering mechanism or a quality-qualified benefit.

Naively scaling the complete8-pair validation work to512 pairs gives499.8s. Production omits duplicate fast-path checks, but query sizes vary and closed-loop policies add actions;600s is therefore not a guaranteed budget. Freeze an adequate finite bound before any larger run and never truncate heldout membership to meet it.

Existing384-query GPU timing rows were also summarized without quality access. Mean per-query medians forR20/50/100k: producer wall428.381/429.603/431.074us; setup49.078/48.710/48.858us; ADC85.863/85.898/85.927us; selection213.284/215.198/217.690us; separately measured feature path342.763/337.823/340.799us. Instrumented phase sums and post-selection feature timing are not substitutes for actual closed-loop timing. Confidence feature cost remains a material engineering question.

Bindings: freeze `d1df0d3419c722c9e25790e34b62aa92b10da0c372efa674b0e7043cd67e963e`; result `abc121d9f78110761eac29f99457de72b59b8e040256c96ae251563d356e2669`; driver `72bc670180a7ea7c3533b7226d5f6b34feb0602e799e0b4a11bea5c6b28ea078`; tested model `411a19c5662f32e77225235c7ce97c0b2e94b59c282cdc89a69d15138aa762de`. Remote artifacts: `resident6/two_query_bank_development8_v1/` and launch log. Local compact artifact: `two_query_bank_development8_compact.json`.
