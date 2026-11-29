# Admission origin, FIFO and slot refill

Current probe protocol makes every input job available at measurement origin, admits in input order, and fills free slots immediately. The prior reference validated only slot capacity and downstream causality. Two actual source mutations insert 1 ps before initial admission or after a job release. Both probes exit 0 and pass the old reference. The fixed reference rejects both, as well as a globally shifted trace and reversed job admission order.

This is a declared arrival/admission policy, not an OCP requirement or HAVEN timing fact. The check applies only to this all-ready fixture; arbitrary external arrival times require a separately versioned protocol. No production timing, frozen windows, thresholds, or fit parameters changed. The reference still consumes observed media readiness and is not an independent NAND simulator.

The first implementation incorrectly checked elapsed-time admission before the first t=0 event; normal positive tests exposed that error. The final guard applies only after an observed timestamp. Failed attempt metadata is retained.

Final validation: both compiled mutants rejected; six archived pipeline positives with 78 stage negatives, prior retirement/FIFO negatives and two origin/order negatives pass; six live bounded cases and batch-result pairs / 32 negatives pass; native CPU FAISS candidates at nprobe 1 and 4 with ten negatives pass. These are correctness checks, not calibration or qualified high-recall ANNS measurements. Performance remains disabled. CI includes actual mutants and raw artifacts.
