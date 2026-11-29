# Long-window build differential and protocol lock

This increment keeps the frozen random-window-v2 simulation protocol and the
integer 5% criterion unchanged. No runtime, link, cache or sense timing changes.
Old four failing curves and both old 600-second CHECK timeouts remain archived.

`red-protocol.json` records seven metadata edits accepted by the previous audit.
The numeric runner did NOT actually use the looser text: this was a provenance
validation defect, not evidence of loosened numerical acceptance in the old runs.
The validator now checks the entire typed JSON protocol, including arrival,
mapping, window selection, fit/validation separation and the baseline verdict flag.
18 protocol mutations are rejected, including float/int and bool/int substitutions.

The new build comparator checks the entire exported sense/completion stream,
summary, and stderr (including count and rolling digest of all DeviceTrace events).
It also reruns structural accounting and rational-window checks on both archives.
This is stronger than comparing bandwidth curves alone, but the rolling device
digest is not a stored per-event internal trace and CHECK shares the EventLab core.
It is not an independently implemented device or physical timing oracle.

An archived CHECK/indexed 256B long trace is a positive regression fixture.
Eight negative cases reject late-only timestamp corruption, mode substitution,
missing completion summary, invalid exits/timeouts and digest changes. The late
mutation preserves every byte before the final completion. Self-comparison of
the same binary is rejected separately. CTest runs these checks in normal CI.

The long replay uses existing immutable binaries whose hashes match the previous
v2 archive: indexed `133cbe0f555e531e28bea1b33dd7adbb4fba3fa7388ff43a8ceb777359f54bfa`
and CHECK `0766584e627b890ab86758ec76bd2f17967974952a630449623c614a668d99c8`.
They precede the later input-parser hardening (28f1364); no runtime change occurred
between them and that commit. These executions specifically validate the frozen
valid-input v2 mechanisms, not malformed-input behavior of the current wrapper.
The 256B service-v2 CHECK case is reused, with its original status and timing.
New completed cases must be compared before claiming full four-case coverage.

All evidence is CPU-only. No parameter fitting, no GPU/HBM calibration, no ANNS
performance experiment. `performance_ready=false` remains in all verdicts.

A one-second CPU stack sample during the ongoing CHECK measurement is retained.
It shows HostDriver::advance, DeviceDriver scheduling and ReadPath probing costs.
It is a wall-clock execution diagnostic, not simulated-device timing, throughput,
or a proof that the entire run will finish. Sampling does not modify parameters.

## Observed long-run limit

The service-v2/4096 CHECK attempt timed out at 1800 wall seconds. It completed
8451 request records, and every captured stdout byte is an exact prefix of the
indexed reference (including the incomplete trailing line). No final summary or
full device digest exists. The `check-attempt` directory retains the partial log,
stderr, failed status and invalid diagnosis. It is NOT a valid four-curve run.
`partial-prefix.json` reports only prefix evidence. The regression test requires
this actual attempt to be rejected by the full comparator and rejects a one-byte
prefix corruption. Later payload-v3/4096 was not launched after the runner failed.
This execution-cost limit remains open; no simulated workload/window/gate was
reduced to obtain a pass. The separately executed payload-v3/256 case is stored
in `check-payload256`, without overwriting the failure.

The separate payload-v3/256 CHECK execution completed in about 14.83 wall seconds
and exactly matches indexed stdout/stderr. Together with the reused service-v2/256
case this covers BOTH 256B long cases completely. `comparison.json` deliberately
keeps `full_four_case_validation=false`. Final local CTest: 2/2 passed; this is
validation of the auditor and retained artifacts, not completion of the 4KiB run.

Reproduction (use a new directory; failed attempts are immutable):

```
mkdir /tmp/new-long-check
cp calibration/random-window-v2/protocol.json /tmp/new-long-check/
python3 scripts/random_window_long.py /tmp/new-long-check /path/to/check/turnover_probe
# Only if all four cases exit successfully:
python3 scripts/random_window_build_diff.py calibration/random-window-v2 /tmp/new-long-check /tmp/new-comparison.json
python3 tests/random_window_build_diff_contract.py
python3 scripts/random_window_tail_factors.py /tmp/new-tail-factors.json
```

For the separate payload case the exact invocation is
`turnover_probe 256 128 3072 payload-v3`, with decompressed `input.gz` on stdin.
Both binary hashes and CHECK compiler switches are recorded in `execution.json`.
The current runner source was edited for stricter protocol validation while the
original process was already running; Python retained its pre-edit loaded code.
The frozen protocol itself was identical and all saved artifacts were subsequently
checked using the updated validator. No running executable was replaced.

Parent-commit CI snapshot `ci-parent.json`: Faiss closure success; CPU normal tests,
mutation and scan/index stages passed; full-library sanitizer stage still running
when captured. This snapshot is not a final overall CI pass.
