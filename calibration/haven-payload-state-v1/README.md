# Transactional payload state and window-accounting regression

Baseline: `3c87695ca8d93c8ebceedfc7baf2bd99f389a20f`.

The same `repro.cpp` is compiled against the baseline and changed header. With candidate IDs 0 and 41 (100 uint8 dimensions), delivering only page 0 permits one candidate to compute before the second candidate faults. Baseline leaves one partial score and rejects the retry as double compute. The changed implementation commits no scores on failure; delivering page 1 permits a successful two-candidate retry. `before.txt` and `after.txt` preserve both outcomes.

The new lifecycle is Receiving -> Computed -> Selected -> Released. Compute and selection commit only after success. Unexpected/duplicate pages, invalid layouts/candidate IDs, premature selection/release and repeated stages are rejected. An empty page map alone no longer means the job is drained. This is sidecar lifecycle correctness, not device reset/cancel recovery or physical wire-byte transport. Output distances use round-trip double precision; arbitrary IEEE arithmetic calibration remains open.

`haven_payload_contract` uses a scalar integer distance reference and 20 rejected operations, including nonfinite float data and failed-compute retry. Local and CPU-only Linux ASan/UBSan logs are retained. Integration CTest exercises the live EventLab page callback, all three layouts, independent distances/top-k, drop/wrong-page faults and finite-resource backpressure. The sanitizer contract instruments the new header, not an entire new run of the EventLab library; full-library integration is also configured in CI.

## Window scope

`random-window-regression.txt` preserves all four historical failures and 32 trace mutations plus an overcapacity counterexample. An additional 300 fixed-seed cases compare both interval methods to a third, explicit integer-tick oracle. They include coincident endpoints, zero-length intervals, work crossing boundaries, origin shifts and 7x time scaling, and reject occupancy limits one below the independently enumerated peak. These are mechanism-accounting tests, not new random-stream calibration data.

No link, sense, scheduling or acceptance parameters were changed. No fitting was performed. Existing tail-extension observations remain post-hoc diagnostics rather than unseen holdout validation. All hardware, paper-curve and performance acceptance gates remain false.

Final targeted CTest: 4/4 passed (203.50 seconds host time). Three layout cases with two queries each agree exactly with independent scalar/full-sort results; 8 online negative checks passed. Raw traces/status files are under `online-payload/`. These are functional test durations, not simulated performance results.
