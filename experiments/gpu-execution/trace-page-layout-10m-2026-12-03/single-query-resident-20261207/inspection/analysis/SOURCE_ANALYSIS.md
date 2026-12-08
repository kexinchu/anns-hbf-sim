# Source-level profile audit (existing data only)

No kernel edits, GPU launches or new measurements. Representative profile: B / query 0 only.

## Unique-PC hotspot table

PC samples are not time. Inlined source views can repeat PCs; this table deduplicates by PC. Function base 0x7fc6472a7100 matches static HMMA offset 0x34d0.

### SIMT

|Offset|CUDA / header line|SASS|Samples|Long scoreboard|Barrier|
|---|---|---|---:|---:|---:|
|0xff0|resident.cu:60|`LDS R5, [0xbcd8]`|9423|0|9277|
|0x7220|resident.cu:42|`LDG.E R0, [R6.64+-0x4]`|2685|0|2681|
|0x2020|resident.cu:67|`STG.E [R22.64], R21`|2369|2356|0|
|0x1f00|resident.cu:67|`@P3   STG.E [R22.64], R21`|2259|2250|0|
|0x1c30|resident.cu:67|`@P3   STG.E [R26.64], R33`|2203|2197|0|
|0x1da0|resident.cu:67|`@P0   STG.E [R26.64], R35`|2116|2109|0|
|0x1540|resident.cu:66|`LDG.E R20, [R74.64+0x1c]`|1976|0|1972|
|0x2800|resident.cu:73|`BSSY B0, 0x7fc6472a9a00`|1257|0|1243|
|0xfd0|resident.cu:60|`WARPSYNC 0xffffffff`|827|0|0|
|0x42a0|resident.cu:86|`BSSY B0, 0x7fc6472ab480`|785|0|779|
|0x3f20|resident.cu:84|`BSSY B0, 0x7fc6472ab160`|662|0|654|
|0x1160|resident.cu:63|`LDS.64 R20, [0xbcd0]`|356|0|350|
|0x2440|resident.cu:70|`@!P4  F2FP.PACK_AB R32, RZ, R32`|334|325|0|
|0x24b0|resident.cu:70|`LDS R26, [0xbcd4]`|308|0|290|
|0x7200|resident.cu:42|`WARPSYNC 0xffffffff`|295|0|0|
|0x1b20|resident.cu:67|`@P3   IMAD.WIDE R22, R23, 0x400, R24`|269|252|0|
|0x2350|resident.cu:70|`@!P4  LDS R28, [R35+0xbcb0]`|257|0|224|
|0x1550|resident.cu:66|`ISETP.NE.AND P0, PT, R20, RZ, PT`|237|236|0|
|0x2070|resident.cu:68|`BSSY B0, 0x7fc6472a9260`|195|0|186|
|0x4070|resident.cu:85|`BSSY B0, 0x7fc6472ab390`|182|0|174|
|0x4a40|resident.cu:28|`@!P4  BRA 0x7fc6472abb90`|174|0|174|
|0x23c0|resident.cu:70|`@!P3  IMAD.WIDE R26, R26, R27, c[0x0][0x180]`|162|0|0|
|0xee0|atomic_cuda_generated.h:1225|`CCTL.IVALL`|136|136|0|
|0x1e00|resident.cu:67|`@P3   IMAD.WIDE R22, R23, 0x400, R24`|129|115|0|

### Tensor

|Offset|CUDA / header line|SASS|Samples|Long scoreboard|Barrier|
|---|---|---|---:|---:|---:|
|0xff0|resident.cu:60|`LDS R5, [0xbcd8]`|9537|0|9470|
|0x7220|resident.cu:42|`LDG.E R0, [R6.64+-0x4]`|2966|0|2956|
|0x1f00|resident.cu:67|`@P3   STG.E [R22.64], R21`|2427|2414|0|
|0x2020|resident.cu:67|`STG.E [R22.64], R21`|2404|2383|0|
|0x1c30|resident.cu:67|`@P3   STG.E [R26.64], R33`|2224|2221|0|
|0x1da0|resident.cu:67|`@P0   STG.E [R26.64], R35`|2169|2164|0|
|0x1540|resident.cu:66|`LDG.E R20, [R74.64+0x1c]`|2012|0|2004|
|0x2800|resident.cu:73|`BSSY B0, 0x7fc6472a9a00`|1300|0|1286|
|0xfd0|resident.cu:60|`WARPSYNC 0xffffffff`|887|0|0|
|0x42a0|resident.cu:86|`BSSY B0, 0x7fc6472ab480`|809|0|803|
|0x3f20|resident.cu:84|`BSSY B0, 0x7fc6472ab160`|729|0|715|
|0x33a0|resident.cu:77|`@P0   BRA 0x7fc6472aaff0`|462|0|457|
|0x1160|resident.cu:63|`LDS.64 R20, [0xbcd0]`|353|0|347|
|0x7200|resident.cu:42|`WARPSYNC 0xffffffff`|332|0|0|
|0x2440|resident.cu:70|`@!P4  F2FP.PACK_AB R32, RZ, R32`|305|301|0|
|0x24b0|resident.cu:70|`LDS R26, [0xbcd4]`|295|0|273|
|0x2350|resident.cu:70|`@!P4  LDS R28, [R35+0xbcb0]`|283|0|255|
|0x1b20|resident.cu:67|`@P3   IMAD.WIDE R22, R23, 0x400, R24`|277|260|0|
|0x1550|resident.cu:66|`ISETP.NE.AND P0, PT, R20, RZ, PT`|275|274|0|
|0x2ed0|resident.cu:76|`STS.U16 [R24], R27`|229|225|0|
|0x3310|resident.cu:76|`STS.U16 [R24+0x600], R23`|213|210|0|
|0x2070|resident.cu:68|`BSSY B0, 0x7fc6472a9260`|199|0|195|
|0x3040|resident.cu:76|`STS.U16 [R24+0x200], R27`|194|191|0|
|0x4070|resident.cu:85|`BSSY B0, 0x7fc6472ab390`|190|0|181|

## Provenance

- `../resident_source.ncu-rep`: source samples and instruction counters; exported with NVIDIA ncu_report Python API, no profiling invoked.
- `../../overlap_full.json`: separate instrumented correctness pass; overlapping read/pack/score unions must not be added.
- `../../resident_counters_full.ncu-rep`: separate kernel-level hardware counters.
- `../index.html`: original CUPTI event redraw and separate custom timestamps.
- `pc_counters.csv`: all exported unique-PC metrics, including zero-sample executed instructions.
- `source_hotspots.svg`: derived visualization, not an NVIDIA GUI screenshot.

## Interpretation

Page-copy line 67 accounts for 31.76% / 30.07% of samples, not elapsed time. STG at +0x2020 consumes R21 from LDG at +0x1fe0: long-scoreboard here reflects the dependency on the load result, not proof of saturated stores.

Worker line 60 waits for thread 0 to observe a new epoch. Controller line 42 waits while thread 0 waits for all workers. Their samples describe inactive participants during useful work elsewhere; eliminating the barrier does not eliminate its prerequisite.

Tensor line 76 adds 2,779,223 warp instructions; source line 82 SIMT has 1,335,412. Entire kernels execute 9,596,552 / 11,293,574 warp instructions. Tensor HMMA executes 29,822 times, matching the prior hardware counter.

Query matrix b repeats the same query in 16 columns. Only c[row*16] is consumed. With at most 12 live vectors per four-page tile, useful matrix multiply work is at most 12*200/(16*16*208)=4.51%; inactive rows lower this. This is an algorithmic arithmetic-usefulness bound, not hardware utilization.

SIMT uses FP16 stored inputs, converts to FP32 and uses FFMA + SHFL reduction. Tensor uses FP16 matrix inputs and FP32 accumulation. Calling SIMT pure FP16 arithmetic is inaccurate.

Candidate merge takes 439.296 / 438.272 us in the separate detailed pass. The stage includes key gathering, full 4096-key radix sorting, writeback and barriers. Source samples undercount its wall-time importance because worker CTAs are sampled at the epoch barrier while the single controller sorts.

Shared wavefront actual minus ideal: SIMT 699,074, Tensor 245,872. SIMT line 82 alone contributes 589,659. This is contrary evidence against a blanket claim that Tensor worsens shared-memory behavior; it does not negate its additional packing work.

The page backend is actual A6000 GDDR6 memory, not physical HBF. There are no dedicated MMU/TLB counters. Source-level evidence is for one query, and cannot establish the same bottleneck distribution for A/Ac/C.
