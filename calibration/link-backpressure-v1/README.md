# Finite egress vs propagation delay: independent recurrence

Production baseline 747abd6; no production policy, resource or timing change.
The new real HostDriver -> DeviceDriver -> HostDriver probe uses two physical channels, warmed 4KiB pages, SG2, service-v2/payload-v3, egress capacities 1/2/8 entries (64B per entry), response fixed latency 0/10000/100000 ps. Request fixed latency is zero. Warmup is excluded and every run verifies successful data and complete host/device drainage.

All 18 cases / 2304 read commands match an independent finite-capacity recurrence. Input is observed ordered cache-hit arrival a_i, not observed egress-ready or response-issue. With assumed cache access C=100ps, serialized response S=852ps (v2) or 681ps (v3), capacity K and propagation F:

```
ready_i = max(a_i + C, delivered_(i-K))  # prior capacity term omitted for i<K
issue_i = max(ready_i, issue_(i-1) + S) # prior server term omitted for i=0
delivered_i = issue_i + S + F
```

This applies to this ordered hot read fixture. It does not model general out-of-order readiness, reset, retry, cold fills or arbitrary arbitration. It predicts resource acquisition as well as transmission, extending the earlier reference that used actual egress-ready inputs. Actual final completion must equal the latest predicted delivery.

48 negative controls reject: 18 injected 1ps issue/delivery bubbles (flight duration unchanged), 18 incorrect fixed-delay profiles, and 12 incorrect capacity profiles in pressure cases. These are trace/configuration mutations, not compiled production mutations.

For payload-v3 with 10000ps fixed latency, final delivery is 683809/342698/90440ps at 1/2/8 slots. Serialization remains 681ps per command in every case; additional idle time is exactly predicted by the finite resource recurrence. `aggregate_idle_ps` sums intervals between issues across both channels, not wall-clock latency. This is a correctness experiment, not a hardware performance result.

**Model boundary:** retaining the egress lease until delivery, zero additional cache-to-egress copy cost, cache latency, channel geometry and slot counts are implementation assumptions. The recurrence demonstrates implementation/assumption consistency; it does not establish that OCP requires this lease lifetime or that real PHY queues behave this way. Actual cache-hit arrival is still supplied by EventLab. No fit data used; hardware_calibrated=false, paper_curve_reproduced=false, performance_ready=false.

Run `ctest -R '^link_(v3|accounting|backpressure)_contract$' --output-on-failure` after building the three probe targets. All 3 tests passed locally. CI now includes the new target in full-library sanitizer coverage; CI completion is not claimed by this archive.
