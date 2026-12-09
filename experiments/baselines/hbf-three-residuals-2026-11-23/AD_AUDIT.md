# A/D independent source and artifact audit

2026-11-23. Read-only examination of current local source, documentation and saved evidence; no tests, simulation, numerical trace replay, GPU work or remote connection executed by this reviewer. Existing artifacts were not edited. Root is separately locating/replaying original descriptors. “Current” below refers to the checked local checkout, not an independently fetched upstream state.

## Simulator qualification: performance gate remains closed

Local repository: `/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/anns-hbf-sim`; HEAD observed `eaaddd3` (“Connect actual A6000 CUDA ANN fixture to byte-backed fault recovery”).

- [README](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/anns-hbf-sim/README.md:3) identifies an experimental, uncalibrated correctness scaffold.
- [ACCEPTANCE](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/anns-hbf-sim/docs/ACCEPTANCE.md:3) explicitly keeps `performance_ready = false`. Its current calibration row says A6000 GDDR6 dependent-load observations only, with no fitted model. Die ports/packet overhead/provenance, HBM fidelity, production ANN integration, faults and held-out timing checks remain open.
- [verify.py](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/anns-hbf-sim/verify.py:134) emits `performance_ready: False`. Saved [bank-ANNS verification](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/anns-hbf-sim/build/bank-anns-validation/20261123T163556Z-545d1462/verification.json:4), and current serial/concurrent verification artifacts, also retain false. PASS concerns functional/causal assertions, not performance.
- Recent evidence exists: [full-ring observations](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/anns-hbf-sim/calibration/observations/a6000-fullring-20261123/results.jsonl:1), source SHA `0f2412bc93e41b87d4ce8d844765225018d753de57764f90395a3c52541d76d4`, recorded exit 0. Two sizes, one warmup and seven retained samples each, have `verified:true`. The retained pilot is explicitly partial coverage. [Frozen protocol](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/anns-hbf-sim/calibration/PROTOCOL.md:17) excludes HBM calibration, row timing isolation and HBF validation; no model fit or held-out error result exists in this evidence.
- [CUDA recovery evidence](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/anns-hbf-sim/gpu/README.md:1) adds actual A6000 distance/top-k and scripted byte-backed faults. It is a tiny functional fixture, not a physical HBF transport or production ANN benchmark. The later bank adapter closes a functional integration gap despite older introductory wording still calling it isolated; [extension section](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/anns-hbf-sim/docs/RECOVERY_BANK_REVIEW.md:69) is the current qualification.

Therefore root may perform timing-free descriptor/accounting checks without upgrading this simulator into a QPS, p99, power, or hardware-superiority predictor. The old IVF sector-response model is a separate historical model, not newly calibrated by these A6000 observations.

## Exact q1793/q111 descriptor provenance

The original host is `kexin-server`, project root `/home/kexin/ivf-shared-layout-2026-11-18`, documented in [CURRENT_RUN](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/ivf-shared-layout-2026-11-18/CURRENT_RUN.md:107). This is distinct from cloudsys01 and its A6000 simulator work. The two frozen remote sources are:

| Absolute remote source | Frozen SHA256 |
|---|---|
| `/home/kexin/ivf-shared-layout-2026-11-18/resident8/device_descriptor_interface2_v1/q1793_startup.npz` | `24596131a21dbc7428ba124162fdd30b1f4765b400f06ec84acfc72dab81e27f` |
| `/home/kexin/ivf-shared-layout-2026-11-18/resident8/device_descriptor_interface2_v1/q111_startup.npz` | `04b183fe292a82eb5ad8c7f1aae3e580ea3d5628ee3fd55bf13cd1c1a3c26d43` |

Hashes are preserved in the [frozen summary manifest](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/ivf-shared-layout-2026-11-18/sector_response_fixed2q_v1_summary.json:184). Raw NPZ availability and hashes have **not** been rechecked remotely by this reviewer; local summaries are insufficient to claim that refresh.

[Descriptor generator](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/ivf-shared-layout-2026-11-18/test_device_descriptor_frontend.py:44) binds native reference positions, 317 ordered routed cells, 132-byte raw records, source manifests and corpus hashes. It constructs namespaced addresses from file identity, cell offset and record offset. [NPZ emission](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/ivf-shared-layout-2026-11-18/test_device_descriptor_frontend.py:124) includes `positions`, `cells`, `ends`, `pages`, `masks`, `sector_addresses`, `sector_offsets`, `record_positions`, `record_sector_indices`, and `record_byte_offsets`.

[Historical replay driver](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/ivf-shared-layout-2026-11-18/run_sector_response_model.py:31) verifies unique page dictionaries, expanded sector union and R=20,000. Its `file<<50` namespace and modulo-bank assignment are software/model choices, **not verified physical placement**. These NPZs contain final descriptors, not hardware issue timestamps or sequentially revealed ANN frontiers.

## Independent causal check: why the current re-sense residual is zero

The source agrees with [causal review](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/ivf-shared-layout-2026-11-18/IVF_FRONTIER_CAUSAL_REVIEW.md:5) and [residual screen](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/ivf-shared-layout-2026-11-18/HBF_SECTOR_LEASE_RESIDUAL_SCREEN.md:7): final approximate top-R precedes complete mask construction; exact raw scoring occurs only after all selected payload has arrived. “Adaptive producer” chooses full/tiled workspace, not raw-result-driven candidate revelation.

**All masks being ready does not force every possible scheduler to avoid re-sensing.** The stronger, sufficient argument is: same-page union is available; ordinary admission can keep each admitted page until its known selected sectors drain; final selected payload remains retained; consequently a legal ordinary policy needs each distinct page only once. No unknown next frontier exists in this path.

This is also imposed explicitly by [model initialization](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/ivf-shared-layout-2026-11-18/sector_response_model.py:96), its opening-response gate, protected-slot admission, and [terminal assertion](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/ivf-shared-layout-2026-11-18/sector_response_model.py:326): `senses == len(pages)`. The old replay's zero re-sense is therefore a consequence of its declared fixed-demand policy, not an independent discovery about real HBF tags. Frozen summaries report 13,678/13,724 distinct pages and corresponding senses. Replaying raw masks can verify input counts/provenance and memory feasibility, but cannot invent missing response-dependent demands.

This rejects a re-sense-saving mechanism for this particular final-R path; it does not reject adaptive raw refinement, HNSW causal traversal, multi-query cache retention, or all possible D scheduling residuals.

## Existing retention and fair full-page controls

[Consumer accounting](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/ivf-shared-layout-2026-11-18/SECTOR_RAW_CONSUMER.md:15) replaces compact 132R storage with 192R sector storage. At R=20,000: payload capacity 3,840,000 B; keys 160,000 B; indices 80,000 B; total 204R = 4,080,000 B plus 96 B output. Descriptor persistent storage is separate. The entire 192R payload remains owned through all-arrival scoring; no early sector recycling or streaming compact assembly is implemented.

The historical raw unions are 3,700,608/3,771,520 B. Both fit the final store. Full-page **retain-all** would require about 56 MB per query and is not an equal-budget replacement. However, it is not the strongest full-page baseline: a bounded page can be drained, known-unused sectors discarded, and the useful union retained. A timing-free replay should explicitly account for a temporary 4KiB page, its selected copies, overlap with existing payload ownership and subsequent release. It must not give that comparator an unlimited cache or handicap it by retaining already-known-useless bytes forever.

The historical event model separately assumes 65,536 B endpoint SRAM RX; the [physical consumer](/Users/kexin.chu/Github/paper-manager/Ongoing-Idea/ivf-shared-layout-2026-11-18/SECTOR_RAW_CONSUMER.md:52) implements no such FIFO. Choose either a fixed explicit modeled RX budget on both sides or a counted software buffer; never silently claim measured SRAM. The existing 8MiB driver reserve, producer workspace, descriptors, keys/indices and output remain charged. Runtime-free granularity is not evidence of free capacity. Root must declare whether its cache budget supplements or replaces final payload retention.

## What a new timing-free replay can establish

With original hashes verified, it can establish exact page/sector unions, full-page extra bytes, contiguous-run counts, ownership-capacity feasibility, cache hits/misses under an explicitly defined legal order, and whether any result-dependent later demand exists in the supplied trace. It can expose a missing reserve or invalidate an alleged re-sense opportunity. It cannot establish bandwidth, actual bank conflicts, p99, policy speedups or global optimality. An eviction counter driven by fabricated interleavings is a conditional sensitivity case, not an observed causal trace.

For these two final-R descriptors the appropriate A/D outcome is a bounded mechanism stop unless a separate genuine later-demand trace is supplied. Keep any positive byte/cache finding separate from latency and from complete-query recall. No FTL/controller proposal is warranted by these inputs.

## Follow-up source review: recovered native cohort and planned executor

A separate real native-GPU/O_DIRECT cohort has now been recovered from the local archive `native-anns-io-diagnosis-2026-11-18/native-anns-io-diagnosis-20261118-evidence.tar.gz`. Root extracted `demand_diagnostic_v1_quality/request_{rid}_demands.npz` (1024 requests) into `hbf-three-residuals-2026-11-23/inputs/native_demands/`. This is **not** q1793/q111 and none of their counts/hashes/device budgets are substituted. Root's matching exported vectors/IDs/query/reference arrays have explicit expected SHA256 bindings in `ad_trace_accounting.py`; this reviewer inspected those guards, without hashing/transferring the remote payload arrays or executing the replay.

Reviewed `ad_trace_accounting.py` and `ad_page_drain.cpp` before the planned remote CPU run. The C++ routine splits each disjoint 132-byte record at a possible page boundary, sorts at most 2R fragments by address, constructs one 4096-byte staging fixture, then copies every requested fragment into retained compact output. It checks same-page fragment nonoverlap. Unrequested page bytes are explicitly zero placeholders; no full physical page contents or real read/sense is claimed.

Root incorporated the substantive review corrections: descriptor type/order/index/offset/namespace guards; four-byte alignment; exact page-union and sector-budget assertions; and charging the separately materialized uint64 start-address array. The incremental bound is now:

- retained compact records: 2,640,000 B;
- reserved 2R fragment slots of 16 B: 640,000 B (actual vector capacity checked);
- start addresses: 160,000 B;
- one staging page: 4,096 B;
- explicit sort/control-stack reserve: 65,536 B;
- total: **3,509,632 B**, within the common **3,840,000 B** incremental budget.

Original descriptors, producer, scoring state and allocator costs remain equally charged outside this incremental comparison; Python validation arrays and immutable source-payload backing are test scaffolding. The reserve is a declared algorithm/workspace provision, not measured process peak memory. Planned acceptance checks compare every reconstructed byte, CPU integer top-10 against both exported references and original native outputs, and logical page visits against the captured unique-page union. These checks have **not run** at this audit point. One visit per logical page must not be renamed one physical NAND sense.

Final source-review status: no remaining identified blocker to this narrowly scoped correctness/address-accounting run once transfer authorization is resolved. This does not approve any timing/performance inference. Root reports that automatic approval review blocked the upload pending specific destination/data authorization; this reviewer has not transferred traces and will not do so while approval is pending.

The separately reviewed B/C HNSW accounting also received fixes: bypass-aware offline caching, nonnegative capacity guards, and legal ordinary controls retaining all C+1 budgeted page slots with in-place replacement reception. OPT(C+1) remains an optimistic fixed-stream bound because free bypass may relax receive-space constraints. This removes forced staging invalidation as a claimed residual. See `BC_SOURCE_REVIEW.md`; no numerical run by this reviewer.

## Completed A/D v2 audit: ordinary selective drain included

2026-11-23, later evidence. This addendum supersedes the earlier pre-run/approval status: root reports user-authorized upload and completed remote CPU replay on cloudsys02; no transfer approval remains pending. This reviewer inspected final source and the retrieved result and ran local JSON/hash consistency assertions only, not another trace executor or hardware experiment. Original v1 `results/ad/accounting.json` remains separate.

The final `ad_page_drain.cpp` instantiates `drain_units<4096,2>` and `drain_units<64,3>`. The second is an ordinary selected-sector control: sort all known record fragments by address, drain each selected 64B unit once, and compact requested bytes into retained output before advancing. Four-byte alignment makes three fragments sufficient: a 132B record begins at sector offset at most 60, so its last byte is at most offset 191. Its page counterpart needs at most two fragments. Address ordering also groups sectors of each logical 4KiB page contiguously. No retained page lease, future-dependent demand knowledge, bank placement, or new device command is assumed. The sparse fixtures still populate only captured requested bytes; other bytes are zeros.

Both alternatives use the same declared **3,840,000 B incremental budget**, with their allocations considered separately:

| Charged component | Full-page drain | Selected-sector drain |
|---|---:|---:|
| Compact 132R output | 2,640,000 B | 2,640,000 B |
| Fragment allocation | 640,000 B (2R × 16) | 960,000 B (3R × 16) |
| Start addresses | 160,000 B | 160,000 B |
| Staging | 4,096 B | 64 B |
| Declared sort/control reserve | 65,536 B | 65,536 B |
| Total | **3,509,632 B** | **3,825,600 B** |

The selective arm has 14,400 B headroom. The script charges actual reported vector capacity, not merely fragment count. The reserve and equal external accounting qualifications above remain: this is an algorithm workspace ledger, not measured RSS, allocator footprint, device SRAM, or simultaneous execution of both alternatives.

Independently checked all 1,024 retrieved rows: both byte-identity flags and exact top-10 flag are true; both page-visit counts equal the unique page count; selected-sector visits equal the sector union; all byte/ledger formulas and aggregate sums agree. Exact top-10 is recomputed from full-page output against both exported packed keys and original IDs/distances; byte identity of the selected-sector output establishes the same result for that arm. Local source hashes match the remote result:

- Python SHA256: `a75c9a6a456705f95938af75922799ea81aa70208ade17389ecbbaa692f21bba`.
- C++ SHA256: `ddce8ceace9f3624133ae5af8a855323bf195941dfc2c4335781c2f9ace36634`.
- `results/ad/accounting-v2.json` SHA256: `042379796aee18192d21faca434d1aaa730267279497a17bdab85670612d0fd2`.

The record totals are 10,553,689 unique logical page visits, 59,495,311 selected sectors, 43,227,910,144 full-page bytes and 3,807,699,904 selected-sector bytes. The 11.3527618× ratio is **full-page versus already-compatible selective-drain transfer accounting**, not an unavoidable ordinary-baseline overhead or a new mechanism's benefit. Neither arm repeats a logical page within a query. Flags explicitly remain `measured_senses=false`, `device_model_executed=false`, and `performance_comparison=false`.

**Disposition:** no identified blocker to this narrow correctness/address-accounting conclusion. For these frozen all-ready final candidates, a same-query reread-saving claim has no remaining demonstrated residual after ordinary union, bounded staging and compaction. This does not resolve concurrent traffic, raw-result-dependent revelation, bank scheduling, physical senses, bandwidth, latency, or all A/D mechanisms. No new FTL/controller conclusion follows.
