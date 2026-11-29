# Sorter work audit: correctness does not calibrate time

Primary evidence: HAVEN v1, Table 2 and section 4.1,
https://arxiv.org/html/2603.01175v1 . The paper reports a 256-point bitonic
sorter and a 1 GHz search unit. Those statements do not establish one cycle per
network layer, 36 ns end-to-end per pass, inter-pass startup cost, comparator
precision, SRAM port bandwidth, or initiation interval for overlapping queries.
No new cycle value is inferred or fit here; the existing 36000 ps/pass stays.

Production select() now optionally reports the work it actually executes:
passes, network layers, compare-exchanges. This observes the loop; it does not
replace the predicted pass count or change event reservations. Default callers
and stdout/stderr schema remain unchanged. A 256-element network has 8 expansion
levels, 1+...+8=36 compare layers, and 128 comparators per layer (4608 per pass).
The chosen retained-top100 algorithm processes 256 new candidates initially and
at most 156 thereafter. Its multi-pass policy is our explicit functional choice,
not an assertion about HAVEN's RTL. ID breaks equal-distance ties; this is also
our deterministic semantics, not an inferred hardware property.

Independent contract: all 1024 candidate counts, each with increasing, decreasing,
all-equal and repeated-random scores in shuffled arrival order: 4096 fixtures.
Reference uses nth_element plus sorting the retained subset, not bitonic steps.
A separate queue-packing loop predicts passes; measured layers/comparisons must
match the independent network counts. Includes every boundary at 256,412,568,
724,880 and immediately adjacent sizes, and tests the six-pass maximum at 1024.
Directly supplying scores at the sorter boundary isolates this component; these
fixtures are not claimed as media or distance-computation executions.

Three actual header mutations are rejected: omit the final expansion level,
charge an extra pass, discard previously retained best results. Existing payload
stage/negative tests still apply. Two complete 128/512-candidate FAISS artifact
replays preserve all events and results exactly; no fresh training occurred here.
Linux ASan/UBSan results and local CTest logs are stored separately. This does
not claim full current GitHub CI completion or close numerical precision/physical
latency calibration. No OCP wire, media, mapping or power model changed.

fit_performed=false; hardware_calibrated=false; paper_curve_reproduced=false;
performance_ready=false. Evidence bounds computational work, not physical time.
