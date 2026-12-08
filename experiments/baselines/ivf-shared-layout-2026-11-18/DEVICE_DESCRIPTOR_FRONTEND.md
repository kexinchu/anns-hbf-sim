# Device descriptor frontend: source-review contract

Status: the single authorized remote interface run and independent terminal artifact audit both passed. Scope is actual 8B custom producer, R=20,000, existing validation q1793 and q111 only. This adds ordinary descriptor preparation to the declared OCP 64-byte-request branch C. It is not a new ANN mechanism or an implemented HBF device.

`test_device_descriptor_frontend.py` uses the immutable canonical full 8B files and native2000 candidate references, with complete/audit, full code SHA, layout/centers/book, ordered routes, source and input-stat guards. It takes an exclusive process lock and requires a fresh output directory. No selector, layout, quality policy, or frozen producer source changes.

## Ordering and address contract

The custom full selector emits two increasing input-position runs: strictly below threshold and the selected equal-threshold prefix. Device `radix.state[2]` is their split. A standard parallel binary-search merge scatters each unique position into one ordered array. Tiled custom output is already ordered. This specialized contract does not apply to arbitrary cuVS output.

For routed cell c and local record j, the byte address is `(file_id << 50) + offsets[c]*4096 + 132*j`, where `file_id=c%2`. Page keys are byte keys shifted by12. This is an internal namespace; neither its bit layout nor file parity is asserted to be a physical HBF channel/bank/wire mapping.

CPU startup checks integer page offsets, all per-file nonempty cell extents for disjointness, raw-file bounds, and address range below the namespace bit. Raw records are therefore four-byte aligned. The start offset within a 64-byte sector is in {0,4,...,60}; 132 bytes touch exactly three sectors, including at most two pages. The three-sector bound would be invalid for arbitrary unaligned records. Existing-query references explicitly check address modulo4.

Sorted positions group each routed cell and progress monotonically within it. Cell extents are disjoint and page aligned, so equal pages are adjacent in the expanded sequence, even though different routed cells are not globally sorted by physical address. Two entries per record contain first/last page and their sector masks; a noncrossing record emits a zero-mask duplicate first page. Adjacent dedup, block scans and atomic OR yield exact page masks. Per-page popcount scans emit CSR offsets and unique 64-byte-sector address keys. No host read of output counts is needed by a future device consumer.

Persistent assembly metadata gives ordered record positions, three sector-request indices per record, and its first-sector byte offset. A future consumer can concatenate those three sector responses and take bytes `[offset:offset+132]`. Shared sectors refer to the same request index. The prototype verifies this mapping but implements neither receiving nor assembly execution.

This implicit-address method applies only to original IMI packing or matched within-cell code/raw reorder. Arbitrary cross-cell layouts require their own charged map or structured rewrite. A free 4-byte/vector map at 1B is not assumed.

## Explicit allocation and lifetime contract

Persistent frontend storage is allocated before sizing the producer arena:

| Array | Bytes |
|---|---:|
| Up to 2R page keys and masks | 32R |
| Up to 3R sector keys | 24R |
| Page CSR offsets | 8R+4 |
| Three device count/error words | 12 |
| Record positions | 4R |
| Three request indices per record | 12R |
| Record byte offsets | R |
| 317 raw cell page offsets | 1,268 |
| Alignment/padding allowance | 12 |
| Single owning allocation | 81R+1,296 |

At R20k this is 1,621,296 device bytes, plus 1,268 pinned host bytes. GPU allocator rounding/retained blocks are separately reported by actual pool/free snapshots. Driver reserve remains 8MiB. No RMM allocation is used. Producer metadata, code files, LUTs, raw staging and full/tile workspace remain charged in its existing ledger. Full/tile capacity is recomputed after frontend allocation; old capacity thresholds cannot be inherited.

Only after selection completes, temporary frontend arrays alias the now-dead candidate-score allocation: ordered positions 4R, expanded keys/masks 32R, ranks/groups16R, block totals `4*ceil(2R/256)`, with any alignment checked against owning arena size. At R20k this is 1,040,628 bytes. Selector output and radix state are protected. The next producer call may overwrite this scratch only after all frontend kernels finish. Persistent descriptor output is single-flight and may be reused only after a future consumer finishes; concurrent requests require separately charged storage and synchronization.

The existing 132R compact raw-record buffer does **not** hold the worst-case 192R sector-response payload. This prototype is frontend-only capacity evidence. A later receiver must replace compact storage with 192R sector payload (+60R=1.2MB at R20k, followed by arena resizing), or implement explicitly bounded, charged ingress plus assembly into compact records. Issuer queues/credits, ingress, out-of-order completion/lifetime rules, and raw scoring are not implemented by these descriptors. Existing 12R distance/index allocations do not eliminate those obligations.

## Correctness and timing plan

Before corpus allocation, tiny remote GPU tests cover empty first/second merge runs, interleaved runs, tiled copy, sector63 masks and crossing records. Their CPU oracle enumerates every byte, derives sectors and checks reconstructed 132-byte intervals. No local numerical tests are allowed.

The two existing full-corpus queries then verify exact selected-position sets against frozen native2000 traces, unchanged selector output across scratch aliasing, exact page/mask dictionaries, unique sector union, CSR contents, sorted record positions, byte offsets and every assembly reference. Startup and repeated varying-shape output arrays remain remote. No CPU ID export is part of the serving endpoint.

The primary wall interval starts from already-routed CPU input and includes route raw-offset packing/upload, ordinary producer dynamic preparation/control, setup/LUT/ADC/selection, position merge/copy, page coalescing, sector emission and assembly-reference creation. Events separately bracket producer and frontend; they include host dispatch gaps, not just kernel sums. Completion is GPU descriptors ready, with device counts. Compilation, corpus load, two-query warmup, diagnostic exports/checks and NPZ writes are outside timing. Diagnostic inter-request gaps make this neither sustained-load nor thermal-controlled testing. Three passes preserve both shape orders; no sample64 expansion is authorized.

No page issuer, per-sector AXI command/credit engine, physical HBF response, bandwidth/latency validation, or end-to-end speedup follows from this endpoint. The page/mask descriptor count is not the sector-command count or a measured command issue rate.

## Executed two-query interface

Remote artifacts: `resident8/device_descriptor_interface2_v1/`; full log is the sibling `device_descriptor_interface2_v1.log`. Local aggregate-only copy: `device_descriptor_interface2_aggregate.json`. The reviewed module SHA is `dcb366fed2e5311a2f92502d8dafbcb36c45572b772de6ce9003b26896448dd5`; driver SHA is `d4a00506d2f0c26dcce924f7d2f47a5ec7e60a1246291dd941b5a82cfb90961c`. Both terminal hashes match. The process exited0 and the GPU compute-process list was empty afterward.

All four tiny GPU guards passed, including byte-enumerated crossing/assembly checks. Both startup snapshots preserved the selected output exactly across scratch aliasing. All six timed outputs passed exact frozen candidate sets, page/mask union, unique sector union, CSR and every record's three-sector assembly references. All raw NPZ artifacts remain remote.

Independent CPU-only review checked all eight actual NPZ files, source hashes, namespace/address intervals, candidate parity and complete assembly mappings. It passed and saved `resident8/device_descriptor_interface2_v1/independent_baselines_audit.json`; aggregate local copy is `device_descriptor_independent_audit.json`. This audit does not expand the execution scope.

| Query | Producer path | Pages | Sectors | Median producer interval | Median frontend interval | Median combined wall |
|---|---|---:|---:|---:|---:|---:|
| 1793 | Full | 13,678 | 57,822 | 2.223808 ms | 0.042016 ms | 2.280850 ms |
| 111 | Tiled | 13,724 | 58,930 | 4.171200 ms | 0.048128 ms | 4.232665 ms |

These are three-pass medians on two diagnostic queries, not a population or sustained-serving estimate. Producer intervals include preparation/dispatch gaps; frontend intervals also include ordinary launch overhead. The descriptor endpoint does not transfer the 3,700,608/3,771,520 sector-payload bytes shown by these queries.

The approximately42–49us frontend intervals are finite ordinary-dispatch measurements, not an intrinsic latency floor. Unlike the earlier per-known-query producer graphs with dynamic routed N, this frontend has fixed R and317 route slots and could legitimately reuse startup-captured graphs with stable buffers. That optimization is unmeasured and no graph experiment is scheduled here.

Actual allocation snapshots show a 36,174,920-byte producer workspace, full capacity8,893,984 and tile capacity8,388,608 after adding frontend output storage. Thus q1793 remained full and q111 tiled. Frontend requested1,621,296 bytes (allocator increment1,621,504), aliased1,040,628 bytes of dead scores, and retained1,268 pinned host bytes. Terminal pool used/reserved8,052,332,544 bytes; runtime free8,912,896 bytes. The driver reserve8MiB and existing raw staging2,880,000 bytes remain charged. This validates only the declared frontend with two queries; it does not establish receiver capacity, all-query capacity or end-to-end execution.
