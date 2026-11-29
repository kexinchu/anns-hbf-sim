# Bounded selection semantics for a HAVEN parameter model

[HAVEN v1, §3.1 and Table 2](https://arxiv.org/html/2603.01175v1) describes candidate queues holding up to 1024 IDs/distances and a 256-point bitonic sorter. The reviewed text does not specify how larger candidate sets are reduced, merge latency, comparison precision, or tie ordering. This implementation is an explicitly chosen model extension, not reconstructed RTL or a claim about the authors' algorithm.

`scripts/haven_selection.py` implements a comparator network with 256 positions. Each pass retains the smallest k pairs `(squared_distance, candidate_id)`, then accepts up to `256-k` further candidates. Positive-infinity padding is internal only; nonfinite input distances are rejected. Deterministic ID tie breaking is an assumption. The discarded prefix items cannot enter the final top-k: each already has at least k no-greater retained items. Inductively each pass preserves the top-k of the entire consumed prefix.

For n=1024, k=100, this policy needs 6 passes. A 256-point network has 36 compare-exchange layers, 128 comparisons per layer: 4608 comparators/pass and 27648 total. These are algorithmic operation counts, NOT cycles or silicon area. No clock-to-layer or pipeline-throughput assumption has been assigned, so no latency is reported. k>=256 is explicitly unsupported by this policy rather than silently truncated. n>1024 is exercised only as algorithmic stress, not permission to overfill a hardware queue.

The sorter work array is bounded. The Python input list, retained scores, sidecar pages and EventLab host requests are NOT a full finite SRAM/NSP queue model. Near-storage compute timing, ingress/egress, finite candidate queue admission, HBM concurrency, and reset integration remain incomplete. Full-precision accumulation currently uses Python arithmetic; it is not validated against an unspecified hardware accumulator precision. No performance gate changes.

## Validation

- 3288 cases against independent full sorting, including exhaustive small tied scores and randomized 255/256/257/512/1024/2048-candidate boundaries.
- Independent pass-count and comparator-count formulas; 12 malformed-input checks.
- Existing small candidate loops plus 1024-candidate, k=100 loops on three packed layouts through actual EventLab page completions and sidecar reconstruction. Direct original-vector distances supply the reference; the bitonic code never invokes that sort.
- Test inputs are development fixtures, not calibration holdouts; no fit performed. Existing v1 evidence is preserved in its own directory.

Run:
```
python3 tests/haven_selection_contract.py
python3 tests/haven_functional.py build/turnover_probe /tmp/haven-large large
```
