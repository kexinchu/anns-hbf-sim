# Idle versus saturated same-GPU state: source-only protocol

No actual queued workload, arrivals or heldout labels have been evaluated. `queued_bank_state_model.py` has passed the synthetic semantic checks described below. Do not infer loaded-state results from the completed quiescent-tag result.

Update: authorized synthetic semantic tests now PASS on cloudsys02,11 groups including216 parameterized cold-reference cases,0.068s test-body time under60s/1GiB caps. No workload/GPU/heldout data were accessed. Model SHA `411a19c5662f32e77225235c7ce97c0b2e94b59c282cdc89a69d15138aa762de`; test SHA `c7921ac86fc75d40c1e607fbeae9b2aa1ff6f0a0267dc742fe41e8bdc61188ef`. First launch failed before test execution because the remote root lacked `legacy_simulate.py`; its error log remains preserved. Unchanged sources plus the frozen legacy dependency were staged in a fresh isolated directory and passed. Local evidence: `queued_bank_state_unit_result.json`; remote evidence: `queued_state_review_sources_v1/queued_bank_state_unit_v1/`. Actual idle/saturated workload replay still has not run and awaits measured winning-selector producer times.

## Why admitted state can be stale

In the current legacy model each channel has32 admitted page credits. If no host backlog can refill them, serially serving every admitted page supplies a conservative drain bound of `32*(2.72+4096/24000)=92.501333us`, independently for each channel. Already-progressed senses can only shorten this bound. It relies on the legacy model's unconstrained downstream egress and no added fixed delay. It is not a real-device bound. An observed state at GPU-producer start can therefore disappear before a roughly700us producer completes. The new stronger selector may change that ratio; wait for its measured producer costs.

Queued host requests are different: they refill credits as work drains. They must come from actual earlier query page sets and a declared release schedule, not arbitrary busy-bank delays. Slot tags assigned at admission are reservations; a sensing page is not yet a ready hit. The draft reports protected pages and sensing banks alongside slot tags.

## Only two schedules

Use the fixed development query order and fixed fullADC/R50k background policy. The GPU is single-server FCFS, with measured producer service for each query. No free concurrent producers, replay-driven producer acceleration or hand-selected hot backgrounds.

- **Idle:** submit each application query after the previous reference query's modeled response completes. Its raw requests become eligible after its own measured producer finishes.
- **Saturated:** application queries are queued at the GPU from time0. GPU producer finish times are cumulative measured producer services. Raw batches are released only at those times. This is explicitly synthetic offered load over actual query demands, not a natural arrival trace.

For target j, use only the frozen preceding prefix. For each action, replay identical background releases and resources; target raw release is its GPU start plus that action's measured producer time. Do not clone the state at a common raw-ready time when actions take different producer time: background must advance naturally during each producer. No suffix arrivals are needed for the minimal one-target intervention. Record all prefix-query completions so an apparent target gain cannot hide extra delay imposed on background queries.

For an independent test, freeze the preceding development reference sequence, test order and policy before test outcomes. A finite prefix followed by each target is a one-step counterfactual, not a claim that the chosen target action leaves future states unchanged in a deployed recurrent policy. Size the eventual replay budget after development metadata counts; do not silently truncate requests to fit a wall cap.

## Common service policy and information

All actions use per-bank FIFO and per-channel FIFO, two protected slots,32 page credits/channel, same physical mapping, sense/link parameters and full4096 responses. Coalesce requests to the same currently pending/active page transaction for all consumers. After transaction completion no free GPU payload cache remains; a surviving bank-tag hit still transfers the full page. This is a common ordinary deduplication policy, not a new mechanism. The inherited downstream/receiver assumptions prevent a physical-E2E claim.

The free perfect-state oracle can know the actual queues/tags and modeled future completions, but it must use the same action set and quality constraints. An implementable observer gets only interface-supported state at the actual decision event, with acquisition/prediction cost charged. FullADC confidence features are not available before ADC; do not offer them free at producer start. Ordinary adaptive R gets identical query features, and a state-aware ordinary table/regressor must get the same observable state when comparing policy quality. A predictive queue-aware budget rule is compatible ordinary adaptation unless a further capability residual is demonstrated.

## Tests and kill conditions before any heldout claim

Remote tiny tests must independently check: no-overlap equivalence to the reviewed quiescent replay; cold single-query legacy parity; simultaneous duplicate-page coalescing; late arrival during sense and transfer; re-read after completion; protected FIFO eviction; finite credits; exactly one completion per consumer; identical background across counterfactual arms; and no early raw release before its GPU producer ends. All-R nesting remains explicit.

Report raw-ready queue state, target response and total producer-plus-response, completed background delays, senses/bytes and per-action cost shifts. If saturated releases produce no persistent contention or no meaningful action-cost change, record that result instead of adding imaginary delays. If the only apparent gain is shifting latency to background, do not call it an improvement without a predeclared system objective. Even if costs change, nested feasible-R monotonicity and aggregate-quality allocation remain separate questions: state may alter where to spend a shared quality budget without introducing a new filtering action.
