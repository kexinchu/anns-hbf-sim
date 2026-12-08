# Full1B physical geometry: executable preparation plan

Source/metadata inventory only. No rewrite, candidate extraction, new query, allocation or GPU run was performed for this plan. The current audited inverse covers **813,115,327 vectors in317,586 cells**, not the full1B corpus. The remaining186,884,673 vectors require a full-coverage construction gate before any full-corpus geometry-serving claim.

## Existing immutable inputs and formats

Remote root `/home/kexin/ivf-shared-layout-2026-11-18` on kexin-server:

| Input | Exact bytes | Format |
|---|---:|---|
| `/data/bigann1b-gate/imi-runs/cells.bin` | 67,383,877,632 | file0,502,101,594 records plus per-cell padding |
| `/home/kexin/bigann1b-imi-runs/cells.bin` | 66,833,600,512 | file1,497,898,406 records plus per-cell padding |
| `resident6/full_pq8x6_file0.bin` | 3,012,609,564 | six packed bytes/vector, no cell padding |
| `resident6/full_pq8x6_file1.bin` | 2,987,390,436 | six packed bytes/vector, no cell padding |

Raw records are132 bytes: little-endian original uint32 ID followed by128 uint8 coordinates. Cell `c` resides in shard `c%2`; its raw byte offset is `imi-layout.npz.offsets[c]*4096`. Code record offset is the prefix sum of counts in the same shard; multiplying by6 gives its byte address. `counts`, IMI centers, original IDs, routing317 cells, residual books and distance semantics remain unchanged. Root's complete metadata extent audit verifies all1,048,576 cells and exactly32,767,939 contiguous4096B slots. Dense concatenated slot index modulo256 is **not** the bank: file0 has16,451,142 pages, remainder70.

The actual native source is `adaptive_native_producer.py` plus `ordinary_serving.py`: FULL/TILE kernels unpack each PQ subcode from packed bytes, and stable selection uses the routed input position. The current full resident path loads the two code files and8MiB cell metadata; raw records are not GPU resident. `OrdinaryServing.positions()` host copy/sort is diagnostic and excluded from candidate-ready timing; a real raw-request path must implement and charge its GPU sorting/translation/request generation.

## Smallest physical path

1. Freeze a new **full1B**, query-independent geometry build manifest. Preserve completed A outputs read-only. For existing union cells, reuse and verify the audited inverse slices. For every remaining cell, apply the identical frozen full-cell geometry AST; read all records, not selected candidates. Empty cells are valid. The extra geometry raw payload is24,668,776,836B before any reusable outside-union cache is credited; no unverified cache saving is assumed.
2. Produce fresh two-shard raw/code outputs, one complete cell at a time. For inverse `inv[old]=new`, recover forward `perm[new]=old`; write `newraw[new]=oldraw[perm[new]]` and `newcode[new]=oldcode[perm[new]]`. Copy IDs together with coordinates. Retain each raw cell's original4096B extent/padding and each code cell's original unpadded byte span, so counts/offsets/producer gmeta remain valid. Zero padding deterministically in new files. Never overwrite old files or hardlink then mutate them.
3. Avoid a second full raw read: for missing cells, compute geometry and emit both outputs from the same bounded cell read; for cached cells read the raw/code cell once and apply its validated permutation. Optionally emit a fresh full4,000,000,000B inverse for independent provenance; it remains **offline**, not serving metadata. Maximum known cell1,327,075 records permits bounded per-cell buffers under the existing16GiB CPU limit; certify actual allocation/RSS in the new source review.
4. Journal data-before-checkpoint with file fsync; atomic completion only after all1B records, every cell offset/count, per-cell bijection, retained original-ID/record multiset, code permutation and complete output hashes pass. Add fixed independent full-cell recode samples using retained PQ owner/canonical book. Source/query-free geometry and full dataset membership must be audited independently. Preserve failed outputs; no automatic restart or in-place recovery.
5. Native producer can load the new code paths without changing ADC kernel or IMI routing. Test the existing64 development routes against B's **new-position** candidate sets and score permutation, then read new raw paths using the selected new local rank. Original-ID/integer-L2 top10 ties stay fixed. This is the first actual co-rewrite parity gate; virtual B does not replace it.

## Capacity and I/O accounting

Fresh read-only `df -B1`: `/data` available178,700,308,480B; `/home` available567,780,040,704B. RAM MemAvailable30,504,792,064B. These are snapshots, recheck before launch. Original files and current inverse already occupy storage and remain intact.

New raw files total134,217,478,144B; new6B codes6,000,000,000B; optional full inverse4,000,000,000B; full uint32 directory131,071,756B. Conservative **new persistent output total144,348,549,900B**, excluding manifests, journal, small index, alignment and bounded temporary buffers. Placing all outputs on `/home` fits the observed capacity without deletion; reserve an additional16GiB slack and enforce quota. If retaining original mount placement, `/data` new raw0 is67,383,877,632B; `/home` remaining outputs76,964,672,268B. Separate paid raw placement copy would add134,217,478,144B and must be budgeted; it is not required for an HBF-address model backed by the same host file.

Fused full rewrite reads132,000,000,000B actual raw records plus6,000,000,000B code payload; writes134,217,478,144B padded raw plus6,000,000,000B codes. Hash verification, independent samples, padding and OS I/O are separate counters. Do not add the missing-cell geometry read again if fused with its rewrite read. Current A's already-paid103.496GB construction read is historical sunk cost, not zero-cost preprocessing. No time estimate from sequential bandwidth alone is a measured build time.

## Implicit compact versus paid directory under the same GPU budget

Use the same physical geometry code/raw corpus, fixed candidates/quality contract and actual request order. Implicit compact mapping computes physical page from decoded file/local logical page with the frozen bijective affine/XOR mapping; negligible constants still count. Paid mapping looks up a uint32 physical dense slot for every logical page, then decodes shard/local physical page with the16,451,142 boundary. Allocate the **entire131,071,756B directory**, plus rounding and decoder metadata, in the paid arm before sizing selection scratch. Recompute full/tiled capacity using identical driver reserve, R50k raw staging and GPU budget. Do not allocate the directory after choosing a favorable workspace. Charge lookup/request-generation kernels and first/second-page handling: a132B record may straddle two independently mapped pages and requires reconstruction, not an assumption of adjacent physical records.

Actual SSD backing may use the same geometry file via logical-to-backing resolution while the HBF model applies virtual bank addresses. That is still a modeled HBF placement, not a physical paid-bank rewrite. A real permuted-page backing file would need its own134.217GB output and execution/audit gate. End-to-end comparison must include request generation, routing, translation, raw response and exact rerank; current producer-only timing plus modeled HBF is conditional evidence.

If full raw rewrite is deferred, a valid paid alternative is to rewrite only the6GB codes and keep original raw backing plus **new-rank→old-rank** mapping. A full u32 mapping costs4GB: resident with6GB codes exceeds the observed8.186GB GPU capacity, so it cannot be treated as free GPU metadata. CPU lookup after selected-position transfer can fetch original records, but its PCIe synchronization, lookup, resulting old physical page traffic and CPU resource cost must be measured. It does not realize geometry page-coalescing on the original raw layout. Sparse/remote translation has misses and lookup traffic, and cannot silently substitute the virtual model. Therefore full co-rewrite is the cleanest currently feasible storage path.

## 7B precision comparator remains necessary

Existing `resident6/build6.py` calls Faiss PQ8x6 and asserts `code_size==6`; the corpus is six-byte bit-packed, not eight expanded uint8 labels. Generic FULL/TILE bit extraction can express seven-bit subcodes, but `ResidentProducer` currently explicitly allows only `(4,6,8)`: **7B is not yet an implemented serving configuration**. Known resident6/resident8 inventory found no7B codebook/index/quality trace, not an exhaustive filesystem absence proof.

Prepare a separate frozen PQ8x7 book from the same query-free65,536 residual sample, retained Faiss owner and canonical8×128×16 FP32 book (65,536B). Expected packed code_size7 must be asserted and byte/bit extraction independently checked against Faiss; one billion codes occupy7,000,000,000B. Train/validation selection needs its own quality gate on already used validation, no borrowed6B recall and no new confirmation. A reviewed source change to the allowlist, real allocation ledger, full/tiled policy and actual candidate/rerank parity are required. Geometry7B can be generated in the same geometry rank order once independently qualified; keep6B and7B files separate. The7GB corpus nominally leaves much less scratch than6GB, so capacity/latency must be measured, not inferred from kernel syntax. Existing8B precision evidence remains a companion; geometry6B cannot be declared strongest without this intermediate control.

## Fresh-query gate

Current64 and all1917 training queries derive from previously exposed validation. Old confirmation128 and native confirmation1024 have also been consumed. The arithmetic remainder6,848 BIGANN queries is **not yet certified historically unused**: older diagnostics may have accessed additional rows. First inventory exact query-ID memberships from known project sources, logs and manifests, including broad loops/slices and quality/GT access; form an exposure union without reading new query vectors/candidates/GT. Unknown historical membership prevents a fresh claim, rather than defaulting to unused. If all10k have been used or provenance cannot certify a remainder, a separate source-heldout cohort and its exact-GT compute/storage budget are needed.

Before any fresh use, freeze final representation, map/bank policy, directory budget, routing, exact tie policy, serving path, quality gates and latency protocol. Bind source-ID and content provenance; any equality-only duplicate filtering must be separately authorized, deterministic and recorded before candidate production, with no outcome-driven replacement. No geometry full-corpus construction requires these queries. This plan itself neither opens them nor authorizes fresh evaluation.

Next executable approval unit should be the full-cell streaming rewrite source and independent audit, with a fresh directory, explicit full1B count, storage preflight and resource bounds. No bank-fit or novel algorithm is implied by this ordinary physical-layout implementation plan.
