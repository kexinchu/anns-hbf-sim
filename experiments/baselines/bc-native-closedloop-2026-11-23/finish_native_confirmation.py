#!/usr/bin/env python3
"""Continue the frozen, serial experiment; stop on any failed stage.

This supervisor neither selects from test results nor retries failed cases.
It waits for the already-running revalidation, freezes on tune only, then
executes the predeclared timing, counter and profile matrices in order.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, required=True)
p.add_argument('--revalidation-pid', type=int, required=True)
a = p.parse_args()
root = a.root.resolve()
status = root / 'confirmation-supervisor-status.json'
assert not status.exists(), 'Do not overwrite an earlier supervisor'

def save(phase, **kw):
    row = dict(phase=phase, wall_time_ns=time.time_ns(), **kw)
    status.write_text(json.dumps(row, indent=2) + '\n')
    print(json.dumps(row), flush=True)

reval = root / 'tuning-revalidation-v1'
save('waiting_for_revalidation', pid=a.revalidation_pid)
while not (reval / 'complete.json').exists():
    if not Path(f'/proc/{a.revalidation_pid}').exists():
        save('failed', reason='Revalidation exited without complete.json')
        raise SystemExit(1)
    time.sleep(10)

done = json.loads((reval / 'complete.json').read_text())
assert done['complete'] and done['cases'] == 444, done
stages = [
    ('freeze', [sys.executable, str(root / 'freeze_selection.py'),
                '--root', str(root), '--revalidation', str(reval),
                '--output-prefix', str(root / 'final-v1')]),
]
for suffix in ['test', 'counters', 'profiles']:
    stages.append((suffix, [sys.executable, str(root / 'run_matrix_v2.py'),
                           '--root', str(root),
                           '--matrix', str(root / f'final-v1-{suffix}.json'),
                           '--output', str(root / f'final-v1-{suffix}')]))
for phase, command in stages:
    save(phase, command=command)
    with (root / f'confirmation-{phase}.log').open('xb') as log:
        rc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc:
        save('failed', failed_stage=phase, exit_code=rc)
        raise SystemExit(rc)
save('execution_complete', scope='Raw matrices complete; offline validation still required')
