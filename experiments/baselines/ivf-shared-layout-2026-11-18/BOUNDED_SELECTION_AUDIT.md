# Bounded exact GPU selection audit — 2026-11-18

The standard exact selector no longer needs four N-sized scan arrays. This closes one avoidable capacity cost; it is not a novel research mechanism or a full 8-bit index result.

All compilation, numerical work and GPU experiments ran on `kexin-server`, RTX 4060 Laptop (runtime total 8,186,822,656 bytes), CuPy 14.2. Local files are source and aggregate JSON only. Actual score arrays and logs remain under `/home/kexin/ivf-shared-layout-2026-11-18/resident6/`.

## Algorithm and ownership

`bounded_select.py` uses the existing four-byte radix threshold histogram. It counts less-than and equal-to-threshold items per 256-input block, performs an exclusive prefix over these small block arrays, then emits positions using shared-memory block scans. All less-than-threshold items appear in input order, followed by the first required threshold ties in input order. Thus the selected set exactly matches `(score, input_index)` lexsort, and output ordering matches the prior radix implementation; output is not fully score-sorted.

Input contract: contiguous float32 scores with nonnegative unsigned bit ordering (positive finite values and +0; negative values, -0, NaN and infinity are outside the tested contract), with `0 < R <= N < 2^31`. Actual ADC scores satisfy this contract. No N-sized temporary or implicit CuPy scan exists in the bounded path. The owning workspace retains all kernel pointers; CUDA graphs also retain their input/workspace owners in tests.

Explicit selector workspace is `8*ceil(N/256) + 4*R + 1036` bytes, including output. Scores add `4*N` bytes. At N=8,486,331/R=60,000 this is 506,236 bytes of selector storage and 33,945,324 bytes of scores. The reference selector uses four additional N-sized int32 arrays.

## Correctness

`test_bounded_select.py` passed 23 cases: block-boundary sizes 1/255/256/257/65,537 with singleton, full and middle R; 8,486,331 random, all-equal and densely tied scores at R20k/60k; and actual full-6-bit corpus CPU-ADC scores for queries 1793 and 2817 at both widths. The canonical 6-bit codebook SHA was checked against the lifetime audit before score generation. No temporary FAISS owner was used.

Every case matched CPU lexsort's selected set, and matched the reference GPU radix output array exactly. Warm and captured execution matched. Six retained graph/input/workspace tuples were replayed in sequence five times; all output hashes matched. See `bounded_selection_tests.json`. Actual score files are saved remotely as `bounded_actual6_scores_q*.npy`; these are newly generated canonical CPU-ADC inputs, not the invalid v2–v4 GPU outputs. GPU-ADC numerical agreement is outside this selector-only audit.

## Matched GPU timing

`benchmark_bounded_select.py` compares both selectors as captured graphs on identical resident scores, alternating execution order, using 20 samples after the first launch. Each capture's private memory pool is retained for the entire measurement. This is warm selector-only timing, with no artificial cache flush or corpus ADC.

| Query | N | R | Reference radix median ms | Bounded median ms |
|---|---:|---:|---:|---:|
| 1793 | 8,486,331 | 20,000 | 1.9845 | 1.4520 |
| 1793 | 8,486,331 | 60,000 | 1.9953 | 1.4638 |
| 2817 | 1,217,520 | 20,000 | 0.1380 | 0.2304 |
| 2817 | 1,217,520 | 60,000 | 0.1372 | 0.2294 |

The bounded implementation is faster at the larger tested N and slower at the smaller N. This is not an end-to-end latency claim. Use `bounded_selection_matched_timing.json`; the initial correctness script's mixed ordinary-launch/reference versus captured/bounded timing is not the matched comparison.

## Allocation-only 8GB dummy corpus

`bounded_capacity.py` allocates an 8,000,000,000-byte uint8 dummy corpus, query scores, captured selector, global cell metadata, coarse centers, an 8-bit PQ book/LUT, query metadata, block prefix and input buffers. It replays the selector graph successfully after all allocations in passing cases. There is one reusable query workspace, no concurrent query scratch and no large cache-flush buffer. The dummy corpus is uninitialized and never scanned; this is strictly capacity evidence, not 8-bit indexing, quality or full-query timing.

| N / R60k | Metadata | Result | Explicit live bytes | Final runtime free bytes |
|---|---|---|---:|---:|
| 8,486,331 | existing int64 triples, 24MiB | PASS | 8,062,884,076 | 8,912,896 |
| 10,668,169 | existing int64 triples, 24MiB | FAIL at 2,596,864-byte LUT allocation | 8,069,068,280 at failure | 4,718,592 at failure |
| 10,668,169 | uint32 count/start pairs, 8MiB | PASS | 8,054,902,396 | 17,301,504 |

Runtime allocation rounding/granularity matters: the failed case cannot be treated as fitting merely because reported free bytes exceed the individual requested size. JSON ledger records explicit live arrays, allocator used/reserved bytes and runtime free bytes at each stage; these are live-allocation accounting and snapshots, not a profiler-derived transient peak. The bounded selector itself introduces no dynamically allocated execution temporaries.

The compact metadata layout can derive file parity from cell ID and uses uint32 counts and per-file record starts; only its allocation was tested, not integration of the metadata gather kernel. The existing frozen pipeline was not modified. Its semantic validity and actual gather implementation must be checked before claiming a working compact full-query baseline.

N=10,668,169 was observed for query 815 during the concurrent 2,000-query CPU validation. It is not yet the final maximum, nor a universal query bound. The earlier fixed-16 maximum N=8,486,331 is insufficient to support a general 8GB capacity claim. A larger final maximum needs another capacity test, metadata compaction, or standard tiled/streaming exact selection. No 1B 8-bit corpus was built, and no full-resident 8-bit quality or latency measurement is established.

Subsequent CPU validation update: after 866 queries, the baseline agent reports N=16,358,778 at query 111. This exceeds both tested allocation points. No capacity experiment has yet covered this size, and no 8GB full-resident feasibility claim should be made for the validation workload from the above passing points. Allocation failures here are configuration-specific, not an impossibility result: standard compact metadata and tiled/streaming exact top-R controls remain available.
