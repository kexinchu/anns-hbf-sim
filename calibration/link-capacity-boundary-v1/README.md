# A priori finite-egress saturation boundary

Production baseline cb9daaf. No production timing/policy/resource changes. This is a functional causal intervention, not a performance optimization or hardware calibration.

For serialization S and fixed propagation F, a lease remains occupied for S+F. Sustaining one issue every S requires K*S >= S+F, hence K*=1+ceil(F/S). This threshold is specified **before** execution, with no fitting. We run K*-1, K*, K*+1 for both frozen service models and F=10000/100000 ps:

| Model | S (ps) | F=10000 threshold | F=100000 threshold |
|---|---:|---:|---:|
| service-v2 | 852 | 13 | 119 |
| payload-v3 | 681 | 16 | 148 |

The actual HostDriver -> DeviceDriver -> HostDriver fixture submits eight 8192B parents to warmed two-channel pages, giving 512 read commands per channel. This exceeds three times the largest capacity tested (149); unlike the prior 64-command fixture, the stream can actually exhaust a 148-slot resource. Both entry and payload budgets change together, 64B/entry. No other parameter changes; fixed request latency=0, cache access=100ps, response control=16B, SG2. Same zero-copy and through-delivery lease assumptions as the prior experiment.

All 12 cases / 12288 reads match the independent recurrence from observed cache-hit arrivals. At K*-1 there are positive serialization idle gaps; at K* and K*+1 there are none. The full response-issue and delivered sequences, including identities/channels/timestamps, are exactly identical between K* and K*+1; they differ below threshold. Egress-ready timestamps need not be identical: increased capacity allows earlier reservation. Completion success and full resource drainage are checked by the probe.

Twelve trace mutations delay a final issue and delivery by 1ps while preserving flight time; the recurrence rejects every mutation. These are trace mutations, not production-code mutants. Extracting the reference to `scripts/link_backpressure_reference.py` leaves the prior 18-case raw trace and verdict byte-identical, recorded in `reference-extraction-check.txt`. Four local link CTests pass; CI sanitizer coverage is added but CI completion is not claimed here.

Limits: an ordered hot stream with sufficient offered load; not a general theorem that increasing capacity cannot help other workloads. Reference uses observed cache hits, and zero-copy cache->egress plus retention until delivered remain model assumptions. No OCP claim is made for this physical buffer implementation. No fitting, hardware_calibrated=false, paper_curve_reproduced=false, performance_ready=false.
