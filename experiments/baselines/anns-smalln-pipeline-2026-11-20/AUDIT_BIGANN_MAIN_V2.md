# Independent BIGANN main-v2 CPU audit

PASS:156 saved answer arrays,139,776 query outputs, exact original reference. All4B×4arms×3 repetitions cover resident and serial/async streams;12 pinned-ready control rows separately pass. Calibration choices, same-mainloop pairing, slotrotation and buffer arithmetic pass. Five source/binary snapshots match result SHA.

| Scope | B | Arm | Mode | Mean ms |
|---|---:|---|---|---:|
| host_payload_finite_stream | 1 | dp | async | 254.789871 |
| host_payload_finite_stream | 1 | dp | serial | 356.345490 |
| host_payload_finite_stream | 1 | matrix_fused | async | 243.495657 |
| host_payload_finite_stream | 1 | matrix_fused | serial | 369.783721 |
| host_payload_finite_stream | 1 | matrix_unfused | async | 241.666389 |
| host_payload_finite_stream | 1 | matrix_unfused | serial | 375.101942 |
| host_payload_finite_stream | 1 | same_mainloop_unfused | async | 244.186376 |
| host_payload_finite_stream | 1 | same_mainloop_unfused | serial | 371.914604 |
| host_payload_finite_stream | 8 | dp | async | 183.767783 |
| host_payload_finite_stream | 8 | dp | serial | 280.834697 |
| host_payload_finite_stream | 8 | matrix_fused | async | 181.638082 |
| host_payload_finite_stream | 8 | matrix_fused | serial | 297.378589 |
| host_payload_finite_stream | 8 | matrix_unfused | async | 182.704868 |
| host_payload_finite_stream | 8 | matrix_unfused | serial | 295.007081 |
| host_payload_finite_stream | 8 | same_mainloop_unfused | async | 189.248918 |
| host_payload_finite_stream | 8 | same_mainloop_unfused | serial | 301.839928 |
| host_payload_finite_stream | 32 | dp | async | 176.380408 |
| host_payload_finite_stream | 32 | dp | serial | 271.526424 |
| host_payload_finite_stream | 32 | matrix_fused | async | 188.167388 |
| host_payload_finite_stream | 32 | matrix_fused | serial | 296.029234 |
| host_payload_finite_stream | 32 | matrix_unfused | async | 186.916532 |
| host_payload_finite_stream | 32 | matrix_unfused | serial | 284.580155 |
| host_payload_finite_stream | 32 | same_mainloop_unfused | async | 188.189495 |
| host_payload_finite_stream | 32 | same_mainloop_unfused | serial | 296.263700 |
| host_payload_finite_stream | 128 | dp | async | 191.017013 |
| host_payload_finite_stream | 128 | dp | serial | 273.224650 |
| host_payload_finite_stream | 128 | matrix_fused | async | 192.352331 |
| host_payload_finite_stream | 128 | matrix_fused | serial | 288.084710 |
| host_payload_finite_stream | 128 | matrix_unfused | async | 194.886480 |
| host_payload_finite_stream | 128 | matrix_unfused | serial | 288.347457 |
| host_payload_finite_stream | 128 | same_mainloop_unfused | async | 193.434498 |
| host_payload_finite_stream | 128 | same_mainloop_unfused | serial | 288.663046 |
| pinned_ready_finite_stream | 128 | dp | async | 94.447455 |
| pinned_ready_finite_stream | 128 | dp | serial | 99.509683 |
| pinned_ready_finite_stream | 128 | matrix | async | 96.568377 |
| pinned_ready_finite_stream | 128 | matrix | serial | 114.342132 |
| resident_confirmation | 1 | dp | resident | 0.032706 |
| resident_confirmation | 1 | matrix_fused | resident | 0.044212 |
| resident_confirmation | 1 | matrix_unfused | resident | 0.044692 |
| resident_confirmation | 1 | same_mainloop_unfused | resident | 0.045440 |
| resident_confirmation | 8 | dp | resident | 0.091566 |
| resident_confirmation | 8 | matrix_fused | resident | 0.238117 |
| resident_confirmation | 8 | matrix_unfused | resident | 0.216360 |
| resident_confirmation | 8 | same_mainloop_unfused | resident | 0.218892 |
| resident_confirmation | 32 | dp | resident | 0.245797 |
| resident_confirmation | 32 | matrix_fused | resident | 0.787151 |
| resident_confirmation | 32 | matrix_unfused | resident | 0.775851 |
| resident_confirmation | 32 | same_mainloop_unfused | resident | 0.776107 |
| resident_confirmation | 128 | dp | resident | 0.818712 |
| resident_confirmation | 128 | matrix_fused | resident | 2.940294 |
| resident_confirmation | 128 | matrix_unfused | resident | 3.022604 |
| resident_confirmation | 128 | same_mainloop_unfused | resident | 3.020751 |

Resident means are perbatch; stream/control means cover all896 queries including fill/drain.

- All156 arrays independently match original exact keys; ordinary logs prove submission coverage/slotrotation, while completion drain is supported by hash-bound returned-event synchronization and completed==count assertion, not separate per-query device completion timestamps.
- Resident graph includes conversion where needed,distance,local/global top10 with32MiB touch before graph. It excludes staging/H2D/D2H and graph construction. Primary finite-stream wall includes actual host staging,H2D,consumption,D2H,slotwait,answercopy and final drain, no artificial touch. Do not combine their cache/timing scopes.
- All arms retain the same3 slots and maximum FP32 conversion scratch, with half views aliasing that scratch. Recorded before/after device usage is below32GiB, not continuous hardware peak proof. CUDAgraph/runtime objects have nonidentical metadata sizes; explicit payload/scratch equality does not assert byte-identical total allocator state.
- Pinned-ready control removes initial full896 pin+copy from endpoint, adds2,365,554,688 host pinned bytes and1452.964803ms one-time preparation; totalB128 pinned bytes3,379,394,560. It cannot substitute for primary staging-inclusive results.
- Frozen winners minimize calibration resident graph mean over first128×3. They are strongest measured choices under that metric, not exhaustive optimization of finite-stream endpoint. Same-mainloop unfused holds matrix cfg/API rows fixed but necessarily changes score materialization and selector/merge granularity.
- Actual overlap requires separate completed CUPTI capture. Async APIs and lower walltime alone do not certify overlap. Old main-v1 bookkeeping failure is excluded, not repaired into performance evidence.
- Historical real candidate cohort,R20000,D128 exact semantics only. No candidate generation,NVMe/HBF supply,arrival SLO or global-optimality inference.
