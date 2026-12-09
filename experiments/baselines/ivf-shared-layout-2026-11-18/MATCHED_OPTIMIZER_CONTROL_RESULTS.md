# Matched optimizer cohort control

The root-authorized fixed two-arm fit/page evaluation completed on cloudsys01, without restarts or variant selection. The original optimizer source stayed unchanged. `run_matched_oracle_control.py` SHA256 is `99d5e3ff9262fd48d40c6100dc4d448e9dda635f5fcd6d36a3978b81ed018a3b`; remote directory is `t2i/matched_optimizer_control_v1`. Frozen manifest SHA256: `3c93718289acae8146460a81ed862ae2b28928a3a7618bba8dd0c49a0238249f`. The wrapper saved training membership, checked all source/input hashes and occupancy, froze T before starting O, and recomputed both fit objectives from complete outputs. Local aggregate: `matched_optimizer_control_v1_summary.json`.

Both arms start from the same base-only PCA grouping with the already frozen full-training bank permutation. Each uses width1024, capacity5, 800-byte vectors, seed3819 and two million proposals. T fits the seed20261122 training1024 subset. O deliberately fits the existing test1024 cohort and remains a feasible oracle witness, not an optimum. The exact GPU batch128 candidate policy and original optimizer match across arms.

| Physical layout | Training-subset pages/query | Existing-test pages/query |
|---|---:|---:|
| Initial PCA + frozen training bank map | 760.283203 | 749.151367 |
| T: fit training subset | 497.963867 | 773.806641 |
| O: fit existing test cohort | 783.426758 | 494.158203 |

On existing test queries, T increases page count by 24.655273, while O reduces it by 254.993164. T minus O is 279.648438. T worsens 999 test queries, improves 18 and ties 7. O improves all1024. The aggregate preserves paired normal intervals as descriptive outputs only: fitting O jointly to these queries couples their outcomes, so those intervals are not generalization confidence or fresh qualification.

Both use equal proposal effort, not necessarily equal convergence. Both inherit a bank map fitted on the full training set; only the page-refinement objective is restricted to1024 queries. The reciprocal deterioration supports cohort specialization under this fixed optimizer and rules out the exact optimizer mismatch as the sole explanation for this control's gap. It does not prove all training methods fail, foreknowledge is irreducible, or either layout approximates a population optimum. Training learn-source versus public-test distribution differences remain.

## Completed independent audit and secondary service replay

The data agent independently verified frozen membership, hashes, all10M vectors' occupancy, and every query's distinct-page count. All six layout/cohort combinations then completed the unchanged full-page batch1 model: bank=physicalpage%256, channel=bank%16, two slots,32 logical pages/channel, tR2.72us,24000B/us/channel, all candidates ready, cold state. No bank refit occurred. Local compact aggregate: `matched_optimizer_secondary_compact.json`.

| Physical layout | Test modeled service (us) | Change versus initial | Test mean maximum pages/bank |
|---|---:|---:|---:|
| Initial PCA + frozen training bank map | 20.375354 | — | 7.416016 |
| T: fit training subset | 21.438573 | +5.21816% | 7.809570 |
| O: fit existing test cohort | 16.224677 | −20.37107% | 5.887695 |

T even increases modeled service on its own training subset by0.927521us despite reducing its page count substantially. Thus minimizing total pages is insufficient to minimize the critical bank's service. Refitting banks after regrouping is an existing ordinary control, not a newly demonstrated mechanism; this experiment deliberately holds the physical bank mapping fixed for attribution.

O's20.37% service reduction is the benefit of this fixed optimizer/effort/cohort under the unchanged bank mapping. It is not the historical approximately58.6% oracle witness gain, whose optimization space also included test-informed bank placement and a different fitted layout. Do not splice those witnesses or call either globally optimal. These are modeled isolated HBF service results, not measured hardware or end-to-end latency.

No learned method is reselected from these results; the historical optimizer JSON's generic test-informed label remains verbatim and is corrected by the wrapper's arm manifest. All authorized work in this finite control is terminal.
