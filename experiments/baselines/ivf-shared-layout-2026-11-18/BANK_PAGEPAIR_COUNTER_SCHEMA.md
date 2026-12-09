# Page-pair counter source, input and resource contract

Source: `bank_pagepair_exposure.py`. No full counter executed. It has a cloudsys01 hostname guard and sets BLAS/OpenMP threads to1 before importing NumPy. No GPU context or reserved-query path is used. The independent reviewer may run the small self-test remotely before source freeze.

CLI:

    python bank_pagepair_exposure.py --self-test --output NEW_UNIT_DIR
    python bank_pagepair_exposure.py --manifest INPUT_MANIFEST.json --output NEW_COUNTER_DIR

Both output directories must be fresh. Unit mode requires no corpus input. Full mode remains gated on data preparation, source review and root authorization.

## Input manifest

Use JSON with `sizes: [1024,8192,31744,126976]`, a nonempty `policy_fingerprint` bound by the data owner to the audited native GPU candidate-producer manifest, and `files` entries below. Each entry has `path` (absolute or relative to this manifest), `sha256`, `shape` and NumPy `dtype`. Raw binary files have no headers/trailing bytes.

| Key | Shape | dtype | Meaning |
|---|---|---|---|
| train | [126976,1024] | `<u4` | Actual candidate record IDs in frozen nested row order |
| holdout | [1024,1024] | `<u4` | Actual candidate record IDs in frozen leave1024 holdout order |
| base | [10000000] | `<u4` | Query-free original base-PCA record→page map, full2M pages×5 records |
| train_query_ids | [126976] | `<u8` | Original source query IDs in exactly the train row order |
| holdout_query_ids | [1024] | `<u8` | Original source query IDs in exactly the holdout row order |

Also require `prefix_query_id_sha256`, an object with string keys `1024`, `8192`, `31744`, `126976`; each value is SHA256 of the corresponding prefix of `train_query_ids` as contiguous little-endian uint64 bytes. Require `prior31744_sorted_query_id_sha256`: SHA256 of the **sorted** source query IDs of the previously frozen31744 fit, encoded in the same dtype. This is the reuse membership-set binding; it is not an order hash. The data owner's archived manifest should additionally bind original candidate/source-row membership files and policy provenance; hashes cannot prove the provenance of mislabeled content.

The first31744 training rows are the frozen seed20261126 eligible permutation; the remaining95232 are the predeclared appended learn queries. The counter validates every supplied prefix hash, checks the first31744 set against the reuse binding, and checks train/holdout ID uniqueness and disjointness. It does not invent membership or reorder rows. Data-owner content-disjointness checks remain necessary when different source IDs could denote identical query vectors. Every candidate row is checked for duplicate record IDs/range. File hashes, manifest hash and counter source are rechecked after computation.

## Sampling and storage

One `np.random.default_rng(20261127)` advances through the heldout rows. Sorted unique base-page IDs define lexicographic unordered pair ranks. A binary-search integer decoder avoids floating-point boundary errors. Sample64 distinct ranks, or all if fewer exist. Save `sampled_pairs.json` including source query IDs, source/input hashes and NumPy version **before** recurrence counting, then bind its SHA. There is no bank, latency or recurrence input to sampling.

Deduplicate base pages within each training row. Encode each page/query occurrence as `page*126976 + training_row`, append in2048-row chunks to a uint64 disk-backed array, sort that array in place and derive a page→sorted-training-row CSR. No complete pair graph is allocated. Intersect the two CSR rows for each sampled pair; search the intersection against each nested prefix boundary to obtain recurrence. The same pair artifact is used for all sizes.

Outputs retain per-query fractions, exact sampled-pair recurrence counts and original query IDs. Separate raw arrays give every touched holdout page's distinct-query occurrence count at each prefix. The compact summary averages **per-query fractions** and reports no pair-independent confidence interval. It is an exposed-development sample descriptor, not exact coverage of all edges.

## Conservative memory/disk estimate and execution limits

At most126976×1024 occurrence keys are stored, each8bytes (about1.04GB); dedup reduces this. The CSR query rows require at most4bytes per occurrence (about0.52GB). Input training mmap is about0.52GB, original geometry40MB, offsets/counts roughly32MB combined, and dense four-prefix page exposure32MB. Chunk temporaries are tens of MB; fixed page/query samples and JSON results add modest memory. NumPy's in-place memmap quicksort avoids an additional full-key sort copy. Treat these as design estimates, not measured RSS: process/address-space cap16GiB, one CPU thread, externally bounded runtime, and sufficient scratch disk must be enforced and observed by the wrapper. No numerical execution occurred locally to estimate these values.

Keep temporary keys/CSR and all per-query outputs remote. A compact summary may be mirrored locally. The full counter reads only training, frozen same-source holdout and original base labels; it cannot inspect public or7952 confirmation candidates through this schema.
