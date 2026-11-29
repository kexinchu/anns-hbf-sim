# Explicit payload/query input and numerical policy

The payload adapter formerly generated both backing vectors and query internally; even its float32 fixture contained only small integers. Those tests did not establish correctness for general noninteger inputs.

`HavenPayload` now optionally accepts a dimension-sized finite double query and exactly 1024 vectors of raw bytes. Omitting these retains the old deterministic fixture. Invalid lengths/nonfinite query values are rejected before use; nonfinite candidate results fail transactionally at compute. Loaded data still passes through fetched-page reconstruction. Native float bytes are an in-process sidecar representation, not an OCP wire format. The online demo still uses its default fixture; arbitrary external-file loading in the full online driver remains to be integrated.

For the tested numeric policy, binary32 vector and query input values are promoted to binary64; subtraction, multiplication and serial accumulation each round separately to binary64, with FMA contraction disabled for these CMake targets on GCC/Clang. This is an explicit scalar reference model, not a claim about HAVEN's synthesized 32-MAC rounding, reduction order, precision or physical timing. No tolerance is fitted to the test data.

The new stdin probe transports exact 8-digit binary32 bit patterns, reconstructs pages, computes all scores, then uses the existing bounded multi-pass selector. Python's independent oracle uses exact rational subtraction/product/sum and converts each operation back to binary64 separately. It compares every candidate score exactly, and compares full-sort top-k with tie breaking by ID. Cases contain 1,7,100,256,257,513 candidates (1134 total). Extreme exponents/subnormals/signed zero and comparable-magnitude noninteger cases are separated, to prevent large terms from hiding fractional errors. Identical vectors force tie-order checks. Invalid query/data NaN and infinities and malformed input must fail. This finite suite is not exhaustive IEEE conformance.

Local and CPU ASan/UBSan evidence is archived with input bytes and exact stdout. No GPU or HBF physical timing is measured. Fitting, hardware calibration, paper-curve reproduction and performance gates remain disabled.

Paper boundary: [HAVEN v1](https://arxiv.org/html/2603.01175v1), Sections 3.1 and 4.1/Table 2 describe the distance unit and 32 MACs. We do not infer the exact floating-point reduction/rounding policy from those counts. This test validates the explicitly declared software arithmetic policy only.

Final checks: targeted CTest 3/3 passed. The 9 default online normal/fault traces are byte-identical to the previous archived run. Across local and Linux sanitized numeric runs, 48 input/output/status files are byte-identical. Constructor contract now rejects 23 invalid operations (including query length/nonfinite query/backing length).
