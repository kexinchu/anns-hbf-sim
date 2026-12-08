# Frozen two-swap diagnostic

Before execution of any new swap: width16,L80,full vectors,3 records/page,unchanged trained layout as the common incumbent. Cases are posthoc mechanism studies, not held-out evidence of learning generalization.

A(q3376): swap node3456861 with1160665. Target page457411 currently [2027250,3456861,4754546], first read t3. Donor page1043603 first read t7. Both displaced and incoming nodes were expanded; include both costs. Prior alternative importing2027250 into graph-layout page4754546 is not privileged: both originally arrive t18 in that layout, so no cross-layout trigger-time borrowing.

B(q1336): swap2787543 with5385228. Target page2645 [2944036,5273115,2787543], first read t4. Donor page61649 [3302066,5385228,985842], first read t16. Alternative swapping2787543 with7289085 is rejected as a pure deferral proposal: both their pages are read t4, so it does not implement prior suppress-extra intervention.

Local window: stop after three expansion batches following first affected read, t6 for A and t7 for B. Re-execute from query start with a hard step cap (checkpoint restoration is not implemented). Report fill deficit D=sum(16-expanded)/16 over t0+1..t0+3 and its baseline-minus-swap difference. This is a cheap prioritization feature only. Advance/discovery is never an accepted reward. If capped/nonterminated, final reward is UNKNOWN regardless of D. No state-coalescence shortcut is used because differing layouts can cause later divergence even when frontiers match.

Extend each selected case to completion. Primary diagnostic acceptance: identical ordered final answers, pages<=1.05*baseline and scored<=1.05*baseline, and fewer nonempty demand waves. These 5% caps are predeclared screening tolerances, not calibrated hardware equivalents. G=(R_base-R_swap)/R_base for exact-answer-equivalent,budget-feasible runs; failing gates is rejected, not a fabricated negative round reward. Also retain raw recall and all deltas.

Validate truncated trace against the matching prefix of full replay; full traces against uninstrumented engine; inverses and swap reversibility. Cross-run each swap on both target queries plus a fixed random64-query collateral sample(seed20261207),excluding two target cases. Preserve all results and zero/negative outcomes; no swap changes after seeing results. CPU only,nice15,at most2 threads,no GPU.
