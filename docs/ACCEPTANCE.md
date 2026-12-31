# Acceptance gates

`performance_ready = false` until all applicable gates are reviewed with evidence.

## ANNS replay on the SG3 configuration

[E038](../experiments/E038_anns-sg3-replay/README.md) holds the archived LAION 30M search, GPU page order,
two 2 GiB slots and GPU pricing fixed. The independent-plane 2 µs run gives 37,927.70 and 38,041.01 QPS.
Only the second pass meets the 38,000 QPS threshold. Across 2, 3 and 4 µs the pooled rates are
37,984, 30,333 and 25,135 QPS with independent planes and 10,652, 7,160 and 5,393 QPS under strict bank
ordering. All strict runs exceed 10 ms mean latency. See the [per-pass ledgers](../experiments/E038_anns-sg3-replay/analysis/matrix-001/summary.csv).

The immutable 4 KiB specialization uses EventLab's queue, port IDs, buffers, arbitration, media, cache, Core
and UCIe transfer accounting. It replaces generic scheduling scans and collapses the beat callbacks. Its
[agreement with the normal path](../experiments/E038_anns-sg3-replay/driver/parity.md) is sampled.
The original ordered answers and GPU costs were audited offline. End-to-end GPU timing, peak memory,
device calibration, unconditional 38k throughput and production tail latency remain unverified.

## SG3 single-cube feasibility

[E037](../experiments/E037_hbf-sg3-validation/coordinator/README.md) passes
the initial P0-A/B/C tests of capacity, normal-read accounting and bottleneck
behavior under declared assumptions. The [independent review](../experiments/E037_hbf-sg3-validation/verification/review.md)
covers the same-route correction, sealed inputs, near-simultaneous reads,
eight service points, nine media points and three resource reductions.
The observed host throughput of 3.034400 TB/s over 512 MiB assumes balanced
4 KiB cold bursts, a 192 GB/s return budget per module, a 2 µs sense,
128 independently operating planes and 128 outstanding IDs per module,
plus two 128 GB/s TSV paths per module. The same window at 188 GB/s
delivers 2.971928 TB/s. [Additional 16-channel runs](../experiments/E037_hbf-sg3-validation/verification/full188-independent.json)
at 188 GB/s deliver 2.998821 and 3.000631 TB/s at 128 and 160 MiB per module.
The higher result clears 3 TB/s by only 0.021%. The default E036 profile is unchanged.

Keep the two [bank ordering interpretations](../experiments/E037_hbf-sg3-validation/configs/protocol.md)
separate. Serializing misses within each bank reduces the 1 to 2 MiB/module
incremental rate to 0.515524 TB/s. The 75% wire efficiency and fast media
are model inputs. Full flit timing, device power limits and the physical bank
mapping are open. FlashLab's simultaneous-burst discrepancy still exceeds the
10% diagnostic threshold in three of five seeds after the exploratory stage
changes. A different arrival process cannot clear that failure. Keep the
device, application and performance gates on hold.

## HBF read timing

[E036](../experiments/E036_detailed-hbf-p0/README.md) uses one timing engine,
EventLab HostDriver and DeviceDriver. Its normal-read entry point is
`hbf_detailed_read`. The graph and rolling page servers use the same engine
with their own configurations. Do not transfer validation between profiles
without checking their launch parameters and completion semantics.
The [ANNS fast examples](../examples/anns-fast/README.md) are disabled by default.
Their historical throughput, tail latency and design rankings have no weight in
the performance gate.

| Question | Evidence needed for the restricted normal-read profile | Claim boundary |
|---|---|---|
| Can cold pages bypass the NAND or Core bottleneck? | Reconstruct the bank order, sense duration and 4 KiB fill for each miss. Check shared Core reservations and cache visibility. Change bank count, tR and bandwidth jointly. | The bank mapping, tR, Core rate and bank release rule are assumptions. |
| Can a host exchange one page credit for an arbitrary number of commands? | Compare 64 B commands and capability-enabled bursts for the same ranges. Reconstruct per-channel live IDs, selected MOCS, outstanding parent requests, egress bytes, delivered sectors and final drain. | E036 covers initialized, fault-free reads. Beat observations use a serialized response model. Full AXI handshaking and UCIe flits remain outside this scope. |
| Does correct event accounting establish physical accuracy? | Reserve independent device measurements for validation. Measure isolated misses, cache hits, same-bank conflicts, shared Core saturation and the queue-depth knee before comparing held-out ANNS traces. | No target-device error bound, hardware QPS, P99 or production ranking has been established. |

The [OCP HBF v0.7.0 specification](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf/)
§§5.3.1 and 5.9.2 define the read and command-capacity rules used here. §4.6
gives a mapping example. It does not establish the number of independent sense
operations or tR of a target product. See the [independent review](../experiments/E036_detailed-hbf-p0/verification/review.md).
For the Grade 3 return path, E036 uses the per-module value of 188 GB/s
in §5.1.2.3. The 3,072 GB/s aggregate in §4.2 would imply 192 GB/s over
16 modules. The payload model charges the selected effective rate once.
See the [offline checks and evidence boundaries](research/hbf-accuracy-20261223/integration.md).

## Other profiles and hardware gates

The earlier HAVEN research scope and unresolved resource boundaries are frozen in
[NORMAL_READ_FREEZE_ZH.md](NORMAL_READ_FREEZE_ZH.md). This is an architectural
contract, not an implemented or calibrated HAVEN profile. Fault coverage is not
being expanded. The 91ba633 CI capacity-test timeout is addressed by per-fixture
host execution budgets; see `calibration/ci-capacity-budget-v1/` for byte-identical
traces and local validation. Remote CI success must be checked separately.
Passing software tests does not change this flag automatically.

| Gate | Current scope | Remaining evidence |
|---|---|---|
| OCP protocol subset | 64B, 4KiB assembly, pending forwarding, overlap, credits, explicit ID group | Full ID adapter, broader faults/remap/recovery |
| Timeout | Explicit deadline drain and retry generations | Selected same-tick policy now tested; broader interleavings and autonomous host recovery remain |
| Cache | Two retained pages and same-bank issue order | Conflict/replacement/fault differential reference |
| Core Channel | Finite shared serialization, independent channels | Die ports, packet overhead, parameter provenance |
| HBM | Bounded per-PC bursts; synthetic bank backend integrated into CPU ANNS fixture | Refresh/bank-group fidelity, actual GPU integration and hardware timing still pending |
| ANNS | CPU toy IVF and real A6000 CUDA candidate-distance/top-k equivalence, with scripted recovery | Decoded EventLab + CUDA page path now tested; combined asynchronous wire/GPU faults, production ANN implementation, scale |
| Calibration | A6000 GDDR6 dependent-load observations only; no fitted model | HBM evidence, parameter fit and held-out error tests |
| Performance | CLOSED | Arrival protocol, recall/resource budget, P99 and cache state frozen |

Protocol assertions refer to OCP v0.7 §5.3.1, §5.4.1(6), §5.4.3,
Tables 12/13 and §5.9.2. Timing assumptions are separate from normative rules.
The explicit timeout test checks terminal state, not precise deadline latency.
Same answers do not establish full-library recall or memory residency.
Do not publish QPS/P99, power, or HBF superiority from this validation scaffold.

Reviewer requirements: preserve unmatched commands and raw traces; distinguish
upstream self-tests from independent oracles; report unsupported scenarios as
unsupported; publish configuration and pinned code; keep calibration data separate
from evaluation. Similar predictions from related simulators are not independent
hardware validation. No blanket conservative-bound claim is supported.

See [new recovery/deadline/bank evidence](RECOVERY_BANK_REVIEW.md). New candidate tests do not change the performance gate.

See [A6000 functional recovery evidence](../gpu/README.md). CUDA execution does not change the calibration or performance gate.

See [writeback identity and EventLab integration review](WIRE_ACK_REVIEW.md). The performance gate remains CLOSED.

See [multichannel aggregation and joint race review](MULTICHANNEL_REVIEW.md). Directed reusable program-fail/CUDA races supplement, but do not exhaust, asynchronous fault coverage.

Reset/cancel and permanent-failure functional scope: [review](RESET_CANCEL_REVIEW.md). Physical die reset and calibration remain open; performance stays disabled.

The [device reset review](DEVICE_RESET_REVIEW.md) documents the new physical-media/CSR endpoint, uncertainty assumptions and remaining full-transport integration gap. Performance remains disabled.

See [external-source and mechanism acceptance audit](MECHANISM_ACCEPTANCE_ZH.md) for the current design-use boundary, independent mechanism tests, and unresolved throughput/cache interpretation gaps.

HAVEN workload-sensitive compute is now available as the explicit `mac32-v1`
parameter model: [evidence and uncalibrated assumptions](../calibration/haven-compute-v1/README.md).
It connects candidate count/dimension to online compute reservations. This closes
one fixed-service limitation, not the HAVEN timing gate: per-coordinate throughput,
reduction/SRAM/fill costs, HBM/PQ concurrency and power-limited media still need
independent evidence. Legacy numeric service mode and performance closure remain.

The explicit `mac32-stream-v1` path now starts candidate work after its pages
arrive and waits for every candidate before sorting: [stream evidence](../calibration/haven-stream-v1/README.md).
Its arbitration and service costs remain model assumptions. Page sidecar storage
is not the paper's ID/distance SRAM; streaming does not close that capacity gap.

The opt-in `mac32-stream-frames2-v1` path now bounds in-flight plus resident raw
pages to two per active job and releases them after their last candidate consumer:
[frame evidence](../calibration/haven-frames-v1/README.md). This is a model budget,
not measured SRAM or OCP bank-buffer capacity. Physical calibration and full
reset/cancel coverage remain open.

Fresh full CHECK and Linux full-library ASan/UBSan evidence for these HAVEN
profiles is now [archived](../calibration/haven-fullcheck-v1/README.md): 8 local
CTest passes and 123 Linux/native output/status byte comparisons. This closes
the tested integration/sanitizer gap only; calibration and performance remain
closed, and reset/cancellation of these compute profiles remains unvalidated.

The finite-frame reference now checks the entire admitted-job stage chain and
causal compute scheduling, in addition to page ownership. [Audit evidence](../calibration/haven-frame-audit-v1/README.md)
includes previously accepted missing-stage traces and a real one-ps callback-delay
mutant. These checks constrain the frozen model policy, not physical readiness.

The online HAVEN functional fixture now emits its [actual runtime model identity](../calibration/haven-model-report-v1/README.md) with diagnostics: **one channel / one die / two banks, SG1 48 GB/s, ideal Core link**. This is NOT the SG2 random-window topology or a matched HAVEN HBM2E profile. Fixed stage-link costs, compute costs and page frames remain explicit model assumptions. Primary traces are unchanged; matched external calibration is still required.

The synthetic bank adapter now [skips provably empty cycles](../calibration/bank-idle-v1/README.md)
without changing its simulated clock grid or absolute timing gates. 1600 differential idle
transitions, 3400 negative checks, old/new adapter replay, and the CPU ANNS bank path pass.
This relies on the current model having no autonomous refresh/power events; it is not an
HBM refresh implementation or hardware calibration. Those acceptance gaps remain open.

[Refresh boundary audit](../calibration/hbm-refresh-boundary-v1/README.md) distinguishes
HBXim's optional access-resolved refresh from the synthetic BankAdapter. The latter now
rejects refresh_enabled=true instead of silently ignoring it. Six closed-bank boundary
cases pass through HBXim and OnlineHbm against an analytical reference; open-row recovery,
same-bank refresh, autonomous idle events and full refresh-enabled ANNS remain unverified.

[CPU ANNS opt-in refresh closure](../calibration/anns-refresh-v1/README.md):
`ANNS_HBM_REFRESH=all-bank` enables the donor's existing all-bank refresh in the
online per-PC backend; default remains off and synthetic bank mode rejects it.
Three on/off pairs pass independent lifecycle/top-k/byte checks with nonzero
observed refresh counts. Six open-row/read-write recovery boundary cases pass a
separate analytical formula. This closes the toy CPU integration gap for this
policy, not same-bank refresh, autonomous idle events, full timing compliance,
GPU integration or HAVEN/HBM2E calibration.

[Same-bank refresh scope](../calibration/hbm-same-bank-v1/README.md): 32 closed-bank
phase/bank/group cases agree with an independent formula, and a compiled donor
wrong-bank mutation is rejected. The optional same-bank mode now passes three CPU
ANNS scenarios alongside off/all-bank, with explicit timing provenance. This does
not close open-row same-bank races, autonomous idle refresh or physical calibration.
