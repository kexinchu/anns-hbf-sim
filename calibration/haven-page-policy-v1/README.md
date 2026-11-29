# Optional eligible FIFO policy validation

Frozen inputs: ../haven-cache-concurrency-v1. No parameter fitting, paper topology match or performance claim. Default strict FIFO and historical random-window verdicts unchanged.

Indexed build: 24 paired full-path cases; default stdout/stderr match archived originals byte for byte. Eligible policy passes the independent frame/link/MAC/sort/result oracle. All query results equal default. 51 negative checks pass; 12 original strict-FIFO traces rejected when incorrectly audited as eligible FIFO.

CHECK build: 12 smaller-concurrency paired cases pass, 27 negative checks and 6 wrong-policy rejections. All 12 eligible stdout/stderr match indexed outputs exactly. Large CHECK f32 turnover case reached a 180-second host timeout. This is NOT a completed large CHECK comparison; the timeout is not a modeled latency and does not establish deadlock. Stack sampling showed prior_sense/stage_transactions scan cost. Initial timeout runner did not save partial stdout; that gap is explicitly retained, and capture now covers both default/eligible timeout outputs. No simulated criterion was relaxed.

Initial CTest: 23 HAVEN tests passed, new full CHECK matrix timed out. New policy CTest is explicitly the smaller 12-case CHECK scope; complete 24-case matrix runs separately in indexed haven-matrix CI. Targeted recheck passes; random_window_contract and prior page-pump archive audit pass. Full-library Linux sanitizer for this change remains CI-pending.

Initial diagnostic JSON formatting error is preserved under initial-invalid-json (valid=false), then repaired. An archive assembly assertion initially counted four stale large-case outputs as small cases; final comparison selects the explicit frozen 8-job/4-slot/QD8 inputs and verifies exactly 12. No failed case has been relabeled as a passing large CHECK run.

New policy is a model hypothesis, not HAVEN's verified scheduler or OCP requirement. Observed media completion times remain inputs to the independent lifecycle oracle. hardware_calibrated=false, paper_curve_reproduced=false, performance_ready=false.
