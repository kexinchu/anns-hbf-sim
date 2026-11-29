# Longer random-window diagnostic v2

Protocol and input were frozen before the four runs. CPU EventLab model, indexed execution with Debug assertions and -O2,
no GPU execution, no ANNS performance experiment, no parameter fitting. Every run uses
one identical binary recorded in binary.json. All old v1/turnover-v3 data and verdicts remain unchanged.

Reproduce in a NEW directory, to preserve these archives:

```sh
mkdir /tmp/random-window-repro
cp calibration/random-window-v2/protocol.json /tmp/random-window-repro/
python3 scripts/random_window_long.py /tmp/random-window-repro /path/to/turnover_probe
python3 tests/random_window_contract.py
```

`random_window_long.py DIR` audits an existing archive without running the simulator.
The initial unoptimized CHECK attempt used `/tmp/run-random-v2.py`, preserved under
`initial-debug/execution_driver.py`. It timed out on service-v2/4096 after 600 wall seconds;
its wrapper lost partial stdout, explicitly recorded. The -O2 CHECK attempt also timed out
on that case; it is retained under `check-o2/`. Neither attempt is a valid four-curve run.
The primary indexed run uses `scripts/random_window_long.py` (the invocation started with
a 600-second wall limit; the runner now permits 1800 seconds and preserves timeout output).
This changes only execution budget, not simulated time or acceptance. The completed
service-v2/256 trace and stderr are byte-identical across all three builds. Six additional
small CHECK/indexed fixtures also match completely; other long curves have NOT been
fully cross-checked against CHECK. No mechanism is changed in this increment. The audit and
negative tests are part of `random_window_contract` in CTest. stdout is deterministic gzip;
wall_seconds records only CPU process cost. SHA256SUMS covers the evidence files.

The archived red test shows the previous audit accepted five incorrect summary fields.
The updated audit refuses them. The integer-duration acceptance check is independently
compared to rational payload-rate ratios. It also checks all eight windows and the guard
for conservation/resource/identity violations. These checks do not constitute an independent
implementation of every EventLab mechanism, and do not establish physical timing accuracy.

Local component regression: the first CTest invocation passed turnover_contract, but
link_write_contract and cache_overlap_contract could not start because those optional
executables had not yet been built in this build directory (FileNotFoundError). Both
were then built and the two tests passed. Initial and final logs are preserved. This
was an incomplete build invocation, not a simulator mismatch. No running turnover
binary was replaced. Primary and diagnostic binary hashes are separately recorded.

The runner reuses a completed case only after checking its binary/input hashes and
auditing the full trace. Failed attempts must be moved to a separate archive before retry.
Changing the CPU wall limit is never a means to relax the simulated steady-state criterion.

`diagnosis.valid` means all four logs are complete and pass structural/accounting checks.
It is NOT the steady-state verdict. Each case separately reports
`all_internal_triples_pass_5pct`; all calibration/performance flags stay false even when
that diagnostic criterion passes. A single repeated permutation/new seed is not an IID
random stream or a general stationarity proof.
