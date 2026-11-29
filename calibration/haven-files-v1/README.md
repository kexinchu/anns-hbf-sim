# External packed files on the online EventLab path

Baseline `6d6d5b1`. CLI:

```
haven_online_probe slots page_qd compute_ps layout data.bin query.bin < candidate-jobs.txt
```

Layouts: `u8-128`, `u8-100`, `f32-768`. `data.bin` must contain exactly 1024 packed vectors; `query.bin` exactly one vector. Each stdin row is a candidate-ID group. All groups use the same query; this fixture does not yet accept a distinct query for each concurrent group. uint8 input is byte-valued; float32 input is explicitly IEEE binary32 little endian, converted to the sidecar's native byte representation. Missing, truncated or trailing-byte files fail before simulation. Nonfinite queries fail before admission; nonfinite requested candidates fail transactionally during computation. The complete original protocol initialization, HostDriver, DeviceDriver, page-QD, completion callback, stage reservations and result egress remain active.

The independent Python oracle enumerates byte/page coverage, checks all resource/dependency invariants and compares externally generated scalar exact-rational distances/full-sort top-k. These inputs differ from the built-in fixture; float cases contain signed fractions. Normal runs cover three layouts and two candidate groups each. Negative tests cover dropped/wrong-page data, missing/truncated/oversized files, and query/candidate NaN and +/-Inf. Candidate failure must occur after a page completion and must not emit an affected result or success summary.

This is functional integration with a real-byte sidecar. OCP packets still carry symbolic tokens, not the vector bytes. It is not a physical wire-bandwidth measurement, a full IVF-PQ ANN pipeline, hardware calibration or HAVEN timing reproduction. Compute costs and geometry are unchanged; performance remains disabled.

The initial three-test CTest log predates the expanded nonfinite cases (22 negatives). Final external-file tests contain 27 negatives. Retained input data/query files and candidate rows reproduce normal cases. `bad.bin` is overwritten between negative cases; reproduce individual negative inputs using the versioned test script rather than treating its final contents as the input for every recorded status.

Final local and full-library ASan/UBSan tests passed: three layouts and 27 negatives. All 30 process stdout traces and exit codes match across platforms. Three missing-page failures have different standard-library out_of_range stderr text; preserved in cross-platform.json, not relabeled identical. Original built-in payload regression also passed. Large input data/query files are archived as deterministic gzip; decompress for manual replay.
