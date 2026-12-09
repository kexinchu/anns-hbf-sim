# Review of the pressure-only change

The existing GPU binary is reused byte-for-byte. Distance arithmetic, fused successor extraction and sparse mailbox publication, candidate merge, navigation and stopping remain untouched. The adapter changes only the eligibility of a nonterminal partial demand job when all frames are allocated and no HBF/HBM work is in flight.

The scheduler snapshots normally eligible queries before changing any query phase. A normal job has at least the batch size ready, or all remaining demand ready. If such a job exists, the new rule excludes other partial jobs from this GPU batch; existing control and merge priority remains higher. Completed normal jobs release their scored frames, and the unchanged pump runs again. If no normal job exists, all previously permitted pressure partial jobs remain permitted. This fallback is necessary with tiny staging capacity and is explicitly exercised by stress tests.

There is no frame cancellation, speculative score insertion, hidden read elimination or assumed kernel-time saving. Some nonterminal partial batches can still occur legitimately via fallback. A partial batch need not increase total jobs: exact per-wave ceil(demand/batch) is compared with the actual number. No prediction is made by multiplying extra jobs by a timing constant.

The new flag applies to no-prefetch and both fused variants. Signal timing and batch membership can alter subsequent legal predictions, so this is a real online scheduler comparison, not a frozen-request replay. Exact search paths and final IDs must remain equal across all six conditions.

All formal bursts are logged. Resource-wait replay reconstructs the complete response timeline and separately counts demand admission blocked by occupied frames; the latter overlaps other categories and must not be added. A runnable job can wait for the global GPU batch to finish, including its own previously completed child graph's batch tail; this is not necessarily another query's kernel. Own-score interval means submission-to-child-completion, not pure distance service.

The late-prefetch stress initially rejected mode0 because an inherited checker demanded late speculative activity for every mode. This check now applies only to prefetch modes. The completed search data was retained; run-attempt1.log and events-stress-late-invalid-check.log preserve the failed checker evidence. No search implementation changed to resolve it.

The original simulator exclusion boundary still omits functional gather/setup and host event bookkeeping. The new CPU eligibility scan has not been calibrated as a production host service. All compared GPU service is freshly measured on the guarded A6000 and HBF/HBM requests use the original physical models. Full response values are co-simulation results, not deployed HBF wall-clock measurements.

Postprocessing encountered a Python version compatibility issue: starred tuple indexing accepted by the local interpreter was rejected by server Python3.10. The aggregator now constructs tuple keys explicitly. All768 resource replays had already passed; only aggregation/report/provenance/acceptance were resumed, with no performance reruns or changed observations. postcheck-python310-compatibility-error.log and postcheck-resume.log preserve both stages.
