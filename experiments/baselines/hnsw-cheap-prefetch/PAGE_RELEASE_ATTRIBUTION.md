# Page release-time attribution

Fixed first256 existing fresh diagnostic queries, Gorder/Porder16MiB PQ8t cache, Q1. This is exploratory attribution, not a newly held-out confirmation. Sense2.72µs, shared link/channels/credits, real bank serialization, two bank slots, host cache, admission window and common exact computation remain unchanged.

| Layout | Current-visible page oracle µs | Illegal next-wave exposure µs | Gain µs | Paired95% CI µs |
|---|---:|---:|---:|---|
| gorder | 111.832095 | 98.512524 | 13.319571 | [12.513329590328503, 14.12967283852496] |
| porder | 112.445198 | 99.305422 | 13.139776 | [12.319751178612506, 13.961597850831575] |

The illegal relaxation lets the current wave inspect neighbor-page addresses that are only exposed in the next wave. It does not eliminate sense latency or bank contention. Its13µs gain cannot be claimed as legally achievable prefetch benefit. Because the controller uses greedy deadline admission, this experiment is an eligibility relaxation, not a proof of the mathematical optimum or a rigorous latency lower bound. It must not be added to the separate hardware difference-in-differences.

For the legal control, every future-relevant next-wave candidate whose address is already exposed in the current wave was checked against the current visible-page oracle. Across all waves in both layouts it adds exactly zero new candidates. The existing oracle already considers these pages at the earlier legal wave entry. This set audit does not prove globally optimal issue order under finite admission constraints.

First-needed unique physical page exposure:

- gorder: 179864 pages; at least2waves lead 149038 (82.86%); 1wave lead 25713; samewave 4111; exposure later than first demand 700; never candidate-exposed 302.
- porder: 182733 pages; at least2waves lead 151854 (83.10%); 1wave lead 25984; samewave 3138; exposure later than first demand 1259; never candidate-exposed 498.

Most first-needed pages are exposed early, but a much smaller late-exposure set can remain on the dependency-critical path. Exposure frequency alone therefore cannot bound latency gain. These counts use physical pages, not vectors; all train-pinned requests are filtered consistently.

The hardware factorial separately finds zero gain from infinite bank slots alone in this fixed cache regime. For visible-page oracle, mean unique pages/query is about700 and host evictions are zero, so previously returned pages remain in host cache. This does not imply bank buffer eviction is irrelevant under smaller host caches, cross-query interference or other workloads. After bank sense serialization is relaxed, extra slots can still help in-flight concurrency.

Bootstrap:10,000 paired query resamples, seed20261119. Sources and raw results: `release_counterfactual_remote.py`, `hardware_factor_policy_snapshot.py`, `release_gorder.json`, `release_porder.json`, `page_exposure_audit.json`.
