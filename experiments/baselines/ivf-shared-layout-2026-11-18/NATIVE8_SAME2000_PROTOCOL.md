# Native8B SAME2000 validation preparation

`native8_same2000_custom.py` is a separate quality runner, not a benchmark or fresh confirmation. It evaluates exactly validation query IDs0–1999, R20k, actual complete8GB resident codes, and the existing stable custom selector. The fixed capacity policy is full scores if they fit, otherwise the largest legal power-of-two tile from the existing producer, with8MiB driver reserve and144R bytes of separately allocated raw staging. ADC ties remain `(score, original routed input position)`; final raw ties are `(integer squared L2, original ID)`.

`native_raw_validation.RawValidation2000.evaluate` reranks the actual native-selected positions. No CPU-selected quality substitutes for native outputs. Each query saves its actual positions/route/addresses remotely and appends a durable JSON row. A second replay with retained per-query graph/scratch must return identical positions. Scratch and graphs are released between queries while code, metadata and quantizer owners remain resident. Full score arrays are not copied to CPU; representative score-bit parity is supplied by the separate native interface audit, not claimed as a new full2000 bitwise score comparison.

The runner writes a summary only after all2000 queries finish, terminal source/input guards pass and the raw helper verifies its sources. The summary reports both strict and distance-threshold recall means and fractions at least0.9. Partial per-query rows are progress evidence, not qualification. NPZ records and top10 raw details remain remote.

A stable `native_validation.lock` is held with nonblocking exclusive flock for the entire process. Each NPZ is written to a temporary file, flushed and atomically renamed before its row is appended. Existing output rows cause a fail-closed rejection; this version does not implement resume. The updated helper checks query/GT/base/raw provenance before every raw evaluation and fully verifies validation query/GT hashes and source guards at start and completion.

Before importing GPU modules or reading any query, `--freeze` must name a root-reviewed JSON containing `root_approved: true`, exact source hashes for the runner, helper, producer and three selector dependencies, and this exact policy:

```json
{
  "scope": "native8_same2000_custom_v1",
  "bits": 8,
  "R": 20000,
  "selection": "score_then_input_position",
  "raw_ties": "integer_distance_then_original_ID",
  "capacity": "full_if_fits_else_largest_legal_power_of_two_tile",
  "driver_reserve_bytes": 8388608,
  "raw_staging_bytes": 2880000
}
```

Preparation is not execution authorization. The source must pass independent review and helper interface testing before root writes the freeze and authorizes launch. The cuVS arbitrary-boundary-tie policy is a separate candidate and does not inherit this qualification.
