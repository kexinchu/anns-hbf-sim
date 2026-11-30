# CI capacity boundary: host budget scope repair

Failing remote revision: 91ba633, Actions run 46274899235, test 93/98.
The Python wrapper applied a single 90-second timeout to twelve independent
fixtures. It discarded partial output on TimeoutExpired. The trace showed no
numerical assertion failure. This is not evidence that any device deadline failed.

Local reproduction uses fresh Debug + FCFS CHECK + DEVICE CHECK build, same as
the CPU CI flags. The original binary completes in 110.953 seconds, exit 0.
After adding an optional strictly parsed case selector, each fixture gets its own
90-second host budget. The slowest of twelve is 11.391 seconds in this observation.
The combined 6,147,944-byte trace equals the original byte for byte. All 12 cases,
12,288 commands, four independent capacity-boundary predictions and twelve
negative timestamp mutations still pass. The targeted CTest takes 110.73 seconds.
Three invalid selector inputs fail before simulation. See local-verdict.json.

No workload, queue capacity, arrival, simulated timeout, model clock, or acceptance
criterion changed. No performance optimization is claimed. Separate subprocesses
are legal here because every fixture previously constructed fresh drivers/queues.
CTest's outer host cap is 1140 seconds (12*90 + 60 for auditing/teardown), while a
single stalled fixture still fails after 90 seconds. Execution status and partial
stdout/stderr survive failure. Other tests' budgets remain unchanged.

Original baseline and combined traces are retained compressed with source hashes.
Local success does not assert a GitHub run passed; inspect the commit's CI status.
Hardware calibration, paper reproduction and ANNS performance remain closed.
