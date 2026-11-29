# Immutable page-retirement eligibility

The prior independent checker reset an eligible page's expected release timestamp at every subsequent vector completion. A page that should have been retired at 5869986 ps could instead be retired at 5875384 ps and still pass. The archived altered trace demonstrates this false acceptance. The reference now records only the first eligibility timestamp, matching the declared immediate-retirement policy. This policy is a model assumption, not an OCP timing requirement.

A separate actual C++ source mutation skips retirement for job 0 / candidate 95. The resulting probe exits 0, passes the old reference and fails the fixed reference. Both source and executable output/status are retained. This proves detection of a concrete implementation defect, not just rejection of malformed records. Normal production code is unchanged.

Validation: six full pipeline positives and 78 existing negatives plus one delayed-retirement negative; six live bounded traces / six exact result pairs / 32 existing negatives; native FAISS rerank at nprobe 1 and 4 / ten negatives all pass. The mutation test is added to CI. Full CI must still complete independently.

Hardware calibration, complete paper curve reproduction and performance readiness remain false. Media completions are observed inputs to this reference, not independent NAND latency predictions. First-eligibility checking does not prove all admission, arbitration or device timing behavior.
