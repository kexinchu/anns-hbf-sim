# GPU descriptor frontend independent source review

Status: source reasoning only, before the two-query interface runner. No GPU experiment was performed by this reviewer. The reviewed module is `device_descriptor_frontend.py`; freeze its hash with the eventual runner before execution.

Final runner review: module SHA256 `dcb366fed2e5311a2f92502d8dafbcb36c45572b772de6ce9003b26896448dd5`, driver `test_device_descriptor_frontend.py` SHA256 `d4a00506d2f0c26dcce924f7d2f47a5ec7e60a1246291dd941b5a82cfb90961c`. No source blocker identified for the declared q1793/q111 interface. The driver implements the gates below, including byte-enumerated tiny tests with empty/interleaved merge runs, tiled copy and sector63/page crossings. This is permission to interpret a subsequent successful interface run within its scope, not a claim that it has executed or authorization for sample64 expansion.

The original IMI physical contract supports the implementation: each routed cell appears once, occupies a disjoint page-aligned raw extent, and stores 132-byte records in the same local order as its PQ codes. `adaptive_native_producer.py` BUILD metadata supplies the cell's file parity and routed candidate-prefix start. Thus a selected input position resolves to `(file << 50) + raw_page_offset * 4096 + local_position * 132`. This is an internal address namespace, not a claimed HBF wire address or runtime bank mapping.

The custom full selector returns two ascending position runs, separated by its strict-below-threshold count. Merging those runs is necessary before adjacent page deduplication. The tiled selector already returns ascending positions. With disjoint cell extents, duplicates can occur only within a cell's monotone physical sequence; global sorting by physical page number is unnecessary. This argument does not extend to arbitrary cross-cell learned layouts.

Every record begins on a four-byte boundary and spans exactly three 64-byte sectors, potentially crossing one 4 KiB page boundary. Expanded page masks, adjacent segmented deduplication and the three assembly references are consistent with that contract. Block-prefix handling also supports a page group continuing across a 256-entry block boundary. The current fixed R limit keeps the block-prefix scan within one 256-thread block.

Persistent outputs and record assembly mappings must be allocated before sizing the resident producer arena. The packed storage declares 81R + 1296 bytes, including route raw-page offsets and alignment allowance; the pinned metadata allocation is separate. Temporary arrays alias dead ADC score storage after selection, while selector output and threshold state remain live in separate arrays. This is safe only while the producer and frontend execute serially on the same stream and no later consumer requires the destroyed ADC scores.

Required interface gates before timing promotion:

- Confirm selected positions are identical before and after frontend execution, and record positions are their sorted permutation.
- Compare exact physical page sets, masks and selected-sector union against a CPU reference using the same actual native positions and raw offsets.
- Verify every record's three sector references and byte offset reconstruct its exact 132-byte interval; union equality alone is insufficient.
- Verify cell extent nonoverlap, page alignment, file namespace and legal offset range from the frozen layout metadata.
- Include route-metadata preparation/upload, descriptor kernels and completion in the declared normal-entrypoint boundary; report persistent and peak memory after adding outputs, since capacity and full/tiled classification can change.
- Preserve the original producer configuration, source/input hashes and failures. No graph-cache, CPU candidate-export requirement or actual HBF controller execution is implied.

Descriptor-ready timing is an additional conventional frontend cost. It does not establish 64-byte selective HBF output availability, bank-mapping control, hardware issue cost, raw refinement cost, or measured end-to-end HBF latency. Those remain distinct deployment assumptions and missing stages.

## Completed independent artifact audit

The authorized two-query run completed. `audit_device_descriptor_artifacts.py` then ran CPU-only on kexin-server and passed all eight startup/pass NPZ artifacts. The audit independently reconstructed cell-local addresses and checked frozen native candidates, exact page masks/CSR, unique sector union, file namespace and every 132-byte assembly interval. Current source and manifest hashes matched. Result SHA256: `20d4b77b5f63bbc25dcaabe00270783681a04a826b93a511c2b760fce78a25b6`; local aggregate: `device_descriptor_independent_audit.json`.

q1793 had 13,678 pages, 57,822 sectors and 650 crossing records; q111 had 13,724 pages, 58,930 sectors and 649 crossing records. Each query's arrays were identical across startup and three measured passes. The observed ledger places the 1,621,296-byte frontend allocation before arena sizing, reports 1,040,628 bytes of aliased scratch and 2,880,000 bytes of existing raw staging, and retains 8,912,896 free device bytes after arena allocation through terminal completion. This remains frontend-only evidence; the missing receiver and controller obligations above are unchanged.
