# Installed production selection control

Prior project coverage compared custom radix, bounded and tiled selectors with the earlier CuPy/full-sort path. It did not contain a production cuVS/AIR or RadiK comparison. The custom producer's selection time therefore was not an irreducible cost or a strongest-library result.

The kexin environment already provides cuVS26.8.1, RAFT26.8.0, the public select-k headers and the exported `cuvsSelectK` C API in `libcuvs_c.so`. The installed RAFT header identifies its radix modes as AIR Top-k. [cuVS selection API](https://docs.nvidia.com/cuvs/user-guide/api-guides/other-ap-is/k-selection), [cuVS source API](https://github.com/rapidsai/cuvs/blob/main/cpp/include/cuvs/selection/select_k.hpp). RadiK is a separate available primary implementation, not tested here. [RadiK authors' artifact](https://github.com/leefige/radik).

The finite control calls the installed C API on exactly hash-matched native6B score arrays for the existing validation queries1793 and111, at R20k and R50k. It also checks all-equal scores, repeated ties and finite-float extremes. No corpus is resident in this selector-only experiment; the input arrays are query-local. No fresh confirmation queries are read.

Two policies must be distinguished:

- **Same exact candidate contract:** cuVS selects values/indices, then GPU threshold reduction and deterministic count/prefix/compaction restore `(score,input_position)` ties. All seven cases match CPU lexsort exactly. The selected values match their returned input indices and their maximum is the true kth score.
- **Native cuVS candidate contract:** its own ADC boundary ties may differ. This is a legitimate ANN baseline if independently frozen and validated against the same recall/resource gate, while keeping final raw `(integer_distance,originalID)` ties. It must not be excluded merely because reproducing the old internal candidate contract is expensive. The two-query native-ID diagnostic is a parity screen, not qualification.

## Completed timing and memory screen

Fair ordinary-launch CUDA-event medians, milliseconds; wall medians are separately retained in JSON:

| Query / R | Custom exact | cuVS native selection | cuVS + exact tie repair |
|---|---:|---:|---:|
|1793 /20k|1.433280|1.796096|2.998272|
|1793 /50k|1.329152|1.687552|2.795520|
|111 /20k|3.234816|2.602016|4.745120|
|111 /50k|3.402752|2.822144|5.136384|

This particular repair takes roughly1.2ms/2.3ms for the two input sizes. Its implementation scans the full input using the existing count/prefix/compaction kernels. That cost is not a lower bound on deterministic tie repair and does not establish optimality of the custom selector. Native cuVS is faster on query111 and requires its own quality-policy validation before comparison as a complete ANN serving path.

RMM StatisticsResourceAdaptor records nonzero exact upstream peak allocations:4,259,584 bytes for query1793 and8,196,352 bytes for query111. The library output values/int64 indices cost12R bytes, with separate repair scratch and input arrays. Summing input, library outputs, repair workspace and measured RMM peak gives38,791,144/39,271,144 bytes for query1793 R20k/R50k and74,463,716/74,943,716 for query111. These are selector payload/allocator charges, not a complete resident8B system footprint. The simultaneously allocated custom-comparator workspace is itemized separately and must not be charged to a standalone cuVS deployment. CUDA module/context, allocator rounding/reservation and real corpus/staging must still be measured together.

The JSON's `after_release` snapshot occurs after closing the cuVS resource but before all local closure/graph owners have left Python scope; it is not proof that every CuPy buffer has been released. Full per-stage allocator ledgers are retained. RMM current allocations return to zero when its resource is closed; peak accounting is not inferred solely from endpoint free memory.

The installed C API invalidated CUDA graph capture inside its RMM allocator. The failed process/log is preserved. Authoritative v5 timing runs in a fresh process with an explicit device synchronization and uploaded-input equality check before nonblocking-stream use, outside selection timing. It compares ordinary cuVS with ordinary custom launches; custom and repair-only graph timing are reported separately. A graph-captured repair does not make the whole cuVS call graph-compatible. There is no measured cuVS native ADC pipeline, overlap, full8GB capacity, cold-cache or end-to-end result.

Failed attempts: v1 missing explicit NVRTC loader dependency; v2 invalidated graph capture; v3 unsupported Statistics serialization method. v4 passed numerical checks but lacked an explicit upload fence and is preserved as potentially racy, not authoritative. Valid complete evidence: remote `resident6/cuvs_control_v5/results.json`, log `resident6/cuvs_control_v5.log`; local mirror `resident6/cuvs_control_v5.json`. Source SHA is `110cfca421d1375eb2b62f6e1d529fb3f8ac237b5d6a250ded10f606109937ed`. All seven post-fence parity cases passed; RMM upstream peaks remain nonzero as reported above.

The separate explicitly fenced `resident6/cuvs_native_ties_v4` dump passed uniqueness, kth-threshold and all-strictly-lower inclusion checks. On these two queries at both widths, all twelve native sets (three repetitions each) equal the repaired sets. This is a limited parity observation, not a quality certificate for arbitrary ties on other queries.
