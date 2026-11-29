# Request FIFO and work-conserving page pump

An actual C++ source mutation schedules the ingress request pump 1 ps later. The prior independent reference accepts its complete trace although the declared model schedules eligible FIFO requests immediately. The strengthened reference reconstructs page FIFO from ingress completions and candidate byte coverage, validates submit order, and rejects advancing simulated time while the head can fit within page QD and two per-job frames. It still allows same-timestamp callback interleaving and the declared FIFO head-of-line blocking policy.

This is a model-policy check, not an OCP mandated arbitration/timing rule. Device/media completion times remain observed inputs. It does not independently predict NAND behavior, enforce every same-timestamp callback order, or prove hardware calibration.

Validation: actual mutant exits 0 and passes old reference, then fails fixed reference; 6 live bounded traces and exact-answer pairs / 32 negatives pass. Archived full-stage tests retain 78 negatives plus the prior retirement negative; 3 new same-time submission swaps are rejected across all layouts. Native CPU FAISS candidates at nprobe 1/4 still pass bounded/batch exact comparison and 10 negatives, with low original recalls unchanged. Production simulator timing, frozen windows and fit parameters are unchanged. Performance experiments remain disabled.

Reproduce the mutation: `python3 tests/haven_page_pump_mutation.py BUILD OUTPUT`; BUILD must contain the built EventLab library and copied overlay includes. CI runs the mutation and archives source/output/status.
