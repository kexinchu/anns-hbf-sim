# Fixed-memory tiled exact top-R control — 2026-11-18

The standard streaming top-R control passed numerical and allocation checks. It removes the full-routed-N score-array requirement from GPU selection. This is a strong baseline capacity control, not a novel mechanism, and does not establish actual full-resident 8-bit ADC performance or quality.

All compilation, numerical work, score generation and GPU experiments ran remotely on `kexin-server` (RTX 4060 Laptop, CuPy14.2). Local files contain source and aggregate JSON. The existing 2,000-query CPU validation and corpus files were read-only. Raw score arrays and logs remain in `/home/kexin/ivf-shared-layout-2026-11-18/resident6/`.

## Standard exact algorithm

`tiled_select.py` processes one fixed tile of scores at a time. At each step it selects the best R from the previous R winners plus the new tile. The identity `topR(A union B) = topR(topR(A) union B)` holds under the total order `(score, global input position)`, so discarded prior elements can never reenter the final answer.

Winners are stored in increasing global input position, and every new tile follows all previous positions. A four-byte radix threshold plus stable block compaction therefore preserves lower-global-position threshold ties. Unlike the earlier bounded selector's output order, this selector emits all accepted elements in input-position order. Score gathering uses a separate output array, and global IDs use separate old/new arrays before copying, avoiding read/write alias races.

Real inputs are finite nonnegative float32 with unsigned bit ordering (+0 supported; -0 and negative scores are outside the contract), total N is at least R and below 2^31, and tile size is at least R. +infinity pads unused initial winners and final-tile positions. At least R finite real inputs exist before the first selection, so sentinels cannot enter the answer. Tests include actual maximum-finite float32 scores to verify this boundary.

All candidate scores, winner scores, global IDs, radix state, block counts, outputs and device offset have explicit persistent ownership. One graph is reusable across all tiles: the current offset is read through its retained device array. No full-N GPU score or ID array is allocated. Host score uploads and padding happen before graph replay; a future GPU ADC producer can instead write the current tile, but this integration has not been implemented here.

## Memory bound

For tile T and output R, the explicit workspace is:

`4*T + 20*R + 8*ceil((T+R)/256) + 1040 bytes`.

This includes candidate scores, retained winner scores, both ID buffers, radix selection output, radix block workspace and device offset. With T=1,048,576 and R=60,000, it is **5,429,992 bytes**, independent of total routed N. R20k uses 4,628,744 bytes. Work increases with the number of tiles; the fixed memory bound is not a fixed latency claim.

The 2,000-query routing-only audit reports maximum N=17,066,768 at query1572. The sum of the largest317 physical-cell counts gives an unconditional routed-count upper bound of66,964,403 for this 317-cell layout. Neither bound is needed for workspace sizing. A numerical test covers the latter size with exact lower-index ties, and the allocation test replays64 full tiles across it.

## Correctness and graph lifetime results

`test_tiled_select.py` passed **29 cases** against CPU `(score,index)` lexsort:

- Tiny and tile-boundary inputs with random scores, dense ties and maximum-finite float32 values; R1 and R17, including N=R and partial final tiles.
- N=17,066,768 random and tied inputs at R60k.
- Actual full-6-bit corpus CPU-ADC scores for query111: N=16,358,778 at R20k and R60k.
- N=66,964,403 all-equal inputs, verifying that exactly the first60k global positions survive64 tiles.

Every case passed both ordinary warm execution and captured execution. The two actual-query/width graph owners were retained and replayed alternately for three further sequence passes; output hashes remained exact. The canonical6-bit book SHA was checked against the earlier PQ lifetime audit. Actual q111 scores are saved remotely as `tiled_actual6_scores_q111.npy`; they were generated from the actual full6-bit corpus and canonical book, not from invalid v2–v4 GPU results.

The actual q111 sum of CUDA graph selection time over16 tiles was3.385–3.388ms at R20k and3.499–3.504ms at R60k across two repeats. This excludes score generation/ADC, host-to-device transfers, padding, route selection, corpus access, raw refinement and inter-tile host gaps. It is not an end-to-end benchmark or a matched speedup comparison.

Artifacts: `tiled_selection_tests.json`, `tiled_selection_summary.json`, and the remote `tiled_selection_tests.log`.

## Allocation-only 8GB dummy corpus: PASS

`tiled_capacity.py` allocated the following simultaneously and replayed64 tiled graph steps with exact final output:

| Allocation | Bytes |
|---|---:|
| Dummy corpus | 8,000,000,000 |
| Compact uint32 count/start cell metadata | 8,388,608 |
| Coarse centers | 524,288 |
| 8-bit book | 131,072 |
| 8-bit LUT | 2,596,864 |
| Query metadata | 10,144 |
| Block prefix | 1,268 |
| Input | 3,056 |
| Complete tiled selector workspace | 5,429,992 |
| **Explicit live total** | **8,017,085,292** |

The allocator reported8,017,087,488 used/reserved bytes after allocation and after64 graph replays; runtime reported **55,050,240 free bytes**. These are explicit-live accounting and allocator/runtime snapshots, not profiler-derived peaks. No execution-sized dynamic allocation was introduced by the selector. The graph and every referenced owner remained alive during replay.

Compact metadata integer ranges were checked on the actual layout: max cell count1,327,075; per-file counts502,101,594 and497,898,406, all within uint32. File parity is derivable from cell ID. Actual compact metadata gather integration remains unimplemented; the capacity test only allocates its prescribed storage.

This dummy corpus is uninitialized and never read. No full1B 8-bit code file, actual8-bit ADC graph, quality result or complete8-bit system was built. There is one query workspace and no large cache-flush buffer. Future ADC integration must account for any added state/allocations within the remaining budget, and measure complete cost. Still, the earlier full-score-array allocation failure is not an impossibility result: this standard exact streaming selection control demonstrably fits the dummy8GB allocation without depending on the observed query maximum.

Sources: `tiled_select.py`, `test_tiled_select.py`, `tiled_capacity.py`. Capacity evidence: `tiled_capacity8_dummy.json`. GPU reservation released after completion.
