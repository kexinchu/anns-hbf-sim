# Selected-sector accelerator-facing reference model

This contract defines a new modeled branch C. Its input is the frozen device-resident candidate set and raw-record addresses. Its output is the selected records available to GPU scoring, followed by charged exact scoring/top-k. It retains legacy full-page results under their original contract. It does not reuse the old HBF completion times as sector-response times.

## Specification facts

OCP HBF v0.7.0 §§4.1, 5.2.4 and 5.3 support 64-byte-aligned reads. Read lengths are 64 B–4 KiB in 64-byte units and cannot cross a 4 KiB boundary. §5.3 describes separate 64-byte commands with distinct AXI IDs and optional product-supported bursts. §§5.9.2.1–2 expose separate burst support and command-capacity capability fields. Same-ID completions preserve order; different IDs may finish out of order. Same-bank sense requests are ordered. Two 4 KiB buffers per bank are the default, and issuing a third page can evict the first. The source does not provide a universal command-processing or GPU-endpoint latency. [OCP v0.7.0](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf#page=56)

## Frozen input and ordinary request formation

The GPU frontend converts each selected record to its byte interval, retaining the storage-file/channel namespace. A 132-byte record may cross both sector and page boundaries. Split at page boundaries, round each covered interval to 64-byte sectors, and OR the masks of all selected consumers of the same page. Keep an explicit scatter/assembly description so that a shared sector is returned once and delivered to every selected consumer. Preserve original record IDs and exact result semantics.

The measured preparatory GPU frontend may stop with bounded, device-resident page descriptors, 64-bit sector masks, and assembly metadata. This measures address generation and coalescing. It does not constitute a physical HBF API, prove command issue rate, or measure GPU response reception.

Define two explicit modes.

- **S64 reference** emits one command per selected 64-byte sector. Its command count is the number of set bits across all page masks. Each command has its own live AXI-ID/completion entry.
- **Supported contiguous bursts** emits one command per maximal contiguous run of selected sectors within a page. Each burst occupies one command entry until its final beat completes and reserves buffer space for its response length. Enable this mode only under an explicitly assumed or observed BCS read-burst capability. Sparse mask holes require separate runs. Any coalescing across holes must charge the additional returned sectors.

A page mask is a frontend descriptor, not a hardware command. A command is also different from a 64-byte response beat when bursts are enabled.

## Separate queues and capacities

Maintain and report these capacities independently.

| State | Unit | Lifetime |
|---|---|---|
| Prepared frontend page descriptors | page groups plus masks/consumer metadata | Until all required sector commands have completed and assembly can release the descriptor |
| Active logical page groups | pages per channel/bank | Admission until the group's requested sectors have been safely drained |
| Command queue and AXI IDs | outstanding commands per channel | Accepted issue through completion, including all burst beats |
| Bank cache | two 4 KiB page slots per bank | Fill through overwrite, with current consumers protected by admission policy |
| GPU ingress reservations | bytes and completion records | Reserve before issue, release after response/assembly consumption |
| Compact selected records | complete/partial records and ownership metadata | Until scoring and any dependent computation release them |

The legacy `32/channel` parameter is a logical page-admission limit. It is not the protocol command capacity. For example, 32 admitted pages with all 64 sectors requested imply up to 2048 sector commands if all are issued together. A smaller software command window is valid when below the product capability, but its throttling must be modeled. The OCP MOCS fields report/select command capacity; the model records assumed capability, software issue window and logical page window separately. [OCP §5.9.2](https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf#page=70)

## Admission, sense, drain and completion

For the fixed final-candidate reference, all required masks are known after the frontend finishes. Use an ordinary FIFO per bank and independent scheduling across banks, with finite channel command windows.

1. Admit a page group only when a legal bank slot, command entry and bounded destination reservation are available. A miss pays a full 4 KiB sense even when only one sector is needed. A later group cannot overwrite a slot with required bytes still undelivered.
2. The conservative S64 implementation issues one opening sector on a cold page. Its first response establishes that the page was read. Remaining commands for that admitted page then hit its resident buffer while it remains protected. This avoids assuming unverified same-page in-flight request merging or free host visibility of internal sense completion. A second mode may merge pending same-page commands, but that behavior and its frontend implementation must be declared.
3. A supported burst can return its contiguous requested range after the page is sensed. Charge its beats, response buffering and final completion. Preserve same-ID ordering. In either mode, the model serializes sense operations in each bank.
4. Drain every requested sector of an admitted group before allowing it to be evicted. Unrequested sectors need not be transferred merely to release the page. This is a frontend scheduling policy whose safety follows from the frozen complete mask. A later request to an evicted page pays another sense. Online additions require tracking remaining consumers and cannot inherit fixed-mask completion logic silently.
5. Release a command credit only at its defined response completion. Release ingress ownership only after the assembly/consumer is safe. Mark a record ready only when all its pieces are present. The query finishes after the required scoring/top-k and final-output boundary, not when a response merely reaches an intermediate queue.

The reference frontend is an assumed accelerator-side scheduler. A physical persistent GPU kernel, accelerator queue engine or other implementation would need its own issue, polling/notification and backpressure costs. OCP does not furnish that implementation. A mandatory CPU candidate-ID round trip is not inferred.

## Parameters and resource bounds

Record sense time, fixed ingress latency, command issue/processing rate, command and response wire overhead, response-link bandwidth, GPU acceptance/drain bandwidth, compact-record write/read traffic, memory budget and scoring cost. These remain explicit sensitivity parameters until measured or fixed by a declared product.

Use either an explicit wire-byte model with packetization/header costs and physical link rate, or a calibrated effective payload service model plus command-rate constraints. Do not charge the same framing overhead twice by reducing effective bandwidth and adding it again as wire bytes. Request and response directions may have separate limits; use the selected link's contract. Any optional batch-read hint or controller accumulation timer is another declared assumption.

For a channel c, let M_b be required senses on bank b, D_c returned payload bytes, N_c protocol commands and r_c the command issue capacity. Necessary conditions include

    T >= max_b(M_b * t_sense)
    T >= max_c(D_c / B_payload,c)
    T >= max_c(max(0, N_c-1) / r_c)  [first issue token available at t=0]
    T >= endpoint_response_bytes / B_ingress
    T >= actual_GDDR_read_and_write_bytes / B_memory
    T >= address/response/scoring dependency bound.

These are lower bounds. Their maximum does not predict latency. Finite command windows must be represented by event lifetimes. When every command has a justified minimum residence time L, the channel also satisfies `T >= N_c * L / C_c`; use a suitable differentiated bound for cold-opening commands and warm sectors rather than assigning NAND time to every sector. A steady-state Little's-law expression is not a single-query latency estimator.

For finite ingress C_bytes, cumulative accepted and consumed bytes must satisfy `0 <= accepted(t) - consumed(t) <= C_bytes`. Admission stalls if destinations cannot be reserved. This also prevents old writes from corrupting reused slots. A sector path can still be bottlenecked by request rate or command credits after byte volume shrinks.

## Required sensitivity and reporting

At minimum compare S64 and supported contiguous bursts, multiple independent protocol-command windows, finite ingress capacities, and command/endpoint rates. Recompute response schedules for each choice. Preserve the old sense-time and bank geometry as explicit comparison scenarios, while avoiding a product claim for those parameters.

Report per query page senses, sectors, contiguous runs, actual issued commands, payload/wire bytes, peak command/page/ingress occupancy, command-window stalls, ingress stalls, re-senses and final modeled completion. Verify selected-sector union against original byte intervals, no missing/double delivery, legal page boundaries and command ordering, bounded occupancy and exact final results. Compare layouts and frontend policies under identical protocol and ingress constraints. The current accounting of 9.069293 MB / 3.724526 MB mean sector unions for 6B / 8B supplies payload inputs only; it supplies no revised latency yet.

No GPU experiment or physical HBF operation was performed while writing this contract.


## Concrete event-model primary consumer

`sector_response_model.py` now uses the reviewed 192R sector-payload consumer. The complete immutable sector union receives unique final destinations reserved before issue and retained through subsequent scoring. An undersized final store is rejected. This store replaces the old 132R compact-record destination. The modeled intermediate RX FIFO is additional **assumed endpoint SRAM**, with an explicit capacity and a charged final-store write/drain rate. It is not allocated or validated by the current GPU consumer prototype. A GDDR-backed RX would need its additional receive writes and drain reads charged, and is rejected by this version rather than implicitly treated as SRAM.

A command consumes protocol credit at issue. It reserves RX payload capacity only when response transmission starts, so a slow final-store path backpressures ready bank responses instead of prematurely forbidding cold senses. The credit releases when the complete command response is accepted into RX. RX reservation releases after that payload has been written to its final sector destination. Final destinations remain owned. Bank slots retire in FIFO order after all requested responses have left the page for reserved RX, independently of the later final-store write. All sectors of the first command/burst must be accepted before remaining commands for that cold page become eligible.

Host page admission reserves a bounded future bank slot and page descriptor. Actual residency starts at sense completion. Cold opening commands preserve this same-bank admission order, including when burst lengths differ. The model serializes response commands within each channel and starts final-store writes only after each complete command has arrived. These are explicit conservative scheduling choices. It permits sensing into a free second bank slot while the first page drains.

The modeled stage ends at `final_sector_ready_us`, after every unique sector has reached retained final storage. GPU frontend preparation and direct sector scoring are separately charged components. Request/response rates, first-hop latency, RX capacity and final-store write rate remain declared assumptions. Zero overhead is an optimistic sensitivity setting; it is never presented as a fixed device latency. Analytic invariant tests are in `test_sector_response_model.py` and are to run only on the authorized remote CPU after independent source review.

## Frozen two-query CPU scenario results, 2026-11-18

After independent review and 13 passing analytic tests on the remote CPU, four prespecified scenarios ran on the existing q1793/q111 descriptor masks. No GPU or physical HBF operation was used by this model evaluation. Source, inputs and parameters were frozen before execution; no parameter tuning followed. Raw artifacts remain under remote `resident8/sector_response_fixed2q_v1/`; the local `sector_response_fixed2q_v1_summary.json` contains only the aggregate and hashes.

| Scenario | q1793 final-sector-ready, us | q111 final-sector-ready, us |
|---|---:|---:|
| S64, zero issue interval | 198.568 | 184.968 |
| Supported contiguous bursts, zero issue interval | 198.569 | 184.969 |
| S64, 0.0625 us command interval per channel | 272.601 | 270.376 |
| Supported contiguous bursts, same interval | 199.506 | 185.844 |

Shared assumptions: 256 banks, 16 channels, two bank slots, 32 logical page credits and 256 protocol-command credits per channel; 2.72 us sense; 24,000 B/us request/response bandwidth per channel; zero headers and fixed path latencies; 65,536 B additional assumed endpoint SRAM RX; 3,840,000 B final-sector capacity; 256,032 B/us final-store writes. The final-write rate is a theoretical memory-interface ceiling, not sustainable measured ingress. The finite issue interval is an arbitrary 16 commands/us/channel sensitivity, not a device specification. Burst capability is explicitly assumed.

The two queries require respectively 13,678/13,724 senses, 57,822/58,930 sectors, and 3,700,608/3,771,520 payload bytes. Bursts reduce protocol commands to 18,329/19,499 without changing bytes or senses. The zero-interval scenario almost reaches its bank-sense resource lower bounds of 198.560/184.960 us; this does not establish global optimality outside the specified placement and cold-page policy. At the finite interval, S64 issue-spacing bounds rise to 241.688/244.000 us, and causal scheduling raises completion further. Ordinary supported bursts restore a predominantly sense-limited schedule. Across these scenarios RX peaks at 27,840 B and protocol commands at 111 per channel, below the declared capacities. Retained final destinations are never recycled before scoring.

These are policy-specific modeled response-stage results. They neither reuse legacy full-page H unchanged nor establish hardware latency, measured end-to-end speedup, or a globally optimal oracle. The legacy results retain their original conditional interpretation.
