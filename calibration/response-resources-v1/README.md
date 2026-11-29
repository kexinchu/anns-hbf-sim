# Finite response-resource accounting

Reanalysis of response-prefix-v1 retained QD128/4096B/2048-parent traces, no run
or parameter change. Thirty-two channel ledgers (two link models x16channels)
account egress leases from ready to delivered and queue waits from ready to issue.
Occupancy integration equals independently reconstructed per-command intervals
for262144 commands. The maximum egress occupancy reaches8; a7-slot countermodel
fails in both traces. A hand example plus capacity/leak/duplicate negatives pass.

Mean per64B-command egress queue wait:5658.324615ps service-v2,
4504.713936ps payload-v3. These are simulated command queue waits, NOT parent
latencies, hardware measurements, or a causal explanation of long-stream drift.
Time summed across channels is not wall time and must not be plotted as such.

The8-slot budget and100ps fixed latency are frozen model assumptions, not OCP
requirements. Existing source-level arbitration mutants provide separate error
sensitivity evidence. Full CHECK and physical calibration remain pending;
performance_ready=false. Input traces are immutable response-prefix-v1 artifacts.
