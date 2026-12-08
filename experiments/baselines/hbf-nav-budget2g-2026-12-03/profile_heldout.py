"""Run only in an explicitly coordinated remote A6000 window."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess

assert socket.gethostname().split('.')[0] == 'cloudsys01'
p = argparse.ArgumentParser()
p.add_argument('--arm', choices=['code_heavy', 'nav_heavy', 'raw_heavy', 'joint_ordinary_greedy'], required=True)
p.add_argument('--tag', required=True)
a = p.parse_args()
root = Path('/dev/shm/hbf-nav-budget2g-kec23008-20261203')
home = Path('/home/kec23008/hbf-nav-budget2g-2026-12-03')
freeze = root / f'trained-cal-l4096-{a.arm}-001/summary.json'
cal = json.loads(freeze.read_text())
assert cal['complete'] and cal['eligible']
c = cal['config']
directory = root / ('profile-' + a.arm + '-' + a.tag)
directory.mkdir(exist_ok=False)
env = os.environ.copy()
(directory / 'tmp').mkdir()
env['TMPDIR'] = str(directory / 'tmp')
site = root / 'cuvs2610/lib/python3.13/site-packages'
env.update(CUDA_VISIBLE_DEVICES='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', NSYS_NVTX_PROFILER_REGISTER_ONLY='0')
env['LD_LIBRARY_PATH'] = ':'.join(str(site / d) for d in ['libcuvs/lib64', 'librmm/lib64', 'libkvikio/lib64', 'rapids_logger/lib64']) + ':/usr/local/cuda/lib64'
cmd = ['/opt/nvidia/nsight-systems/2026.1.3/target-linux-x64/nsys', 'profile',
       '--trace=cuda,nvtx,osrt', '--sample=none', '--cpuctxsw=none',
       '--capture-range=nvtx', '--capture-range-end=stop', '--nvtx-capture=capture_region',
       '--force-overwrite=false', '--output=' + str(directory / 'timeline'),
       str(root / 'cuvs2610/bin/python'), str(home / 'native-bridge/serve_endpoint.py'),
       '--out', str(directory / 'run'), '--mode', 'profile', '--freeze', str(freeze)]
for option in ['graph', 'pq', 'codes-mib', 'graph-mib', 'raw-mib', 'K', 'R', 'L', 'width', 'feed', 'algo', 'placement-manifest', 'arm']:
    cmd.extend(['--' + option, str(c[option.replace('-', '_')])])
(directory / 'launch.json').write_text(json.dumps(dict(command=cmd, scope='Separate profiler diagnostic;128 held-out queries, not timing-ranking run'), indent=2))
with (directory / 'profile.log').open('w') as log:
    result = subprocess.run(cmd, env=env, cwd=directory, stdout=log, stderr=subprocess.STDOUT)
assert result.returncode == 0, f'Profile failed: {directory}/profile.log'
assert (directory / 'timeline.nsys-rep').exists(), 'No timeline produced'
summary = json.loads((directory / 'run/summary.json').read_text())
assert summary['complete'] and summary['queries'] == [4608, 4736]
print(json.dumps(dict(complete=True, directory=str(directory), timeline=str(directory/'timeline.nsys-rep'))))
