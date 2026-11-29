# Precision at the top-100 cutoff

Primary comparison context: HAVEN v1 section 3.1 describes 32-bit IDs/distances
and section 4.1 describes a 1 GHz search unit:
https://arxiv.org/html/2603.01175v1 . Neither statement alone establishes its
accumulator format, reduction order, FMA behavior or tie handling. We do not
claim this fixture reproduces HAVEN arithmetic, nor change our binary64 path.

Frozen fixture: one zero query, 101 candidates, binary32 768-coordinate vectors.
IDs 1..99 have first coordinate equal to ID (distances 1..9801). IDs 0 and 100
both start with 4096 (squared distance 2^24). ID 0 has the following extra terms:

| case | extra coordinates | exact ID 0 distance | binary32 sequential accumulator | exact cutoff ID | alternate cutoff ID |
|---|---|---|---|---|---|
| rounding_boundary | 1 | 16777217 | 16777216 | 100 | 0 |
| exact_tie | none | 16777216 | 16777216 | 0 | 0 |
| lost_unit_terms | 1,1 | 16777218 | 16777216 | 100 | 0 |
| representable_gap | 2 | 16777220 | 16777220 | 100 | 100 |

All coordinates, subtractions, and products here are exactly representable;
only accumulation is discriminated. Binary32 spacing above 2^24 is 2. Adding
1 is a tie rounded to the even lower endpoint. Adding two unit terms separately
loses each, even though their exact total 16777218 is representable. IDs break
final equal-score ties in this simulator. This is an exact integer argument,
not a fitted tolerance or claim of a typical workload error rate.

Eight actual EventLab executions (batch and finite-two-frame streaming for each
case) use packed real-byte sidecars. Scores and top-100 match exact integers.
The independent full lifecycle auditor also checks frame/compute/release behavior,
using observed media completion times. Six negative checks reject corrupted cutoff
IDs and the incompatible narrower-precision reference where it differs.

A separately compiled copy of the production header changes only the accumulator
from double to float, with -ffp-contract=off. All four actual outputs match the
analytic alternate column. This is a deliberate faulty implementation relative
to our declared binary64 semantics, not a new supported production arithmetic mode.
The difference is two top-100 set changes of one element each (intersection 99/100),
not a measured ANN Recall@100 claim against an external dataset.

The new CTest fixture orders generation before the accumulator mutation test.
The end-to-end precision test is also included in full-library sanitizer CI;
its GitHub result is not implied by local native tests. No time, media, bandwidth,
arrival, or OCP protocol parameters changed; no calibration or fitting performed.
All hardware_calibrated / paper_curve_reproduced / performance_ready flags are false.
