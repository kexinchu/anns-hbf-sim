"""Run on the remote host after timing/audits; retain byte-level provenance."""
import hashlib
import json
import os
import subprocess
from pathlib import Path

p = Path(__file__).resolve().parent
sim = Path('/tmp/anns-cagra-closure-20261202')


def fingerprint(path, prefix_bytes=None):
    path = Path(path)
    h = hashlib.sha256()
    total = 0
    with path.open('rb') as f:
        while prefix_bytes is None or total < prefix_bytes:
            b = f.read(min(8 << 20, prefix_bytes-total) if prefix_bytes is not None else 8 << 20)
            if not b:
                break
            h.update(b)
            total += len(b)
    if prefix_bytes is not None:
        assert total == prefix_bytes
    return dict(path=str(path), size=path.stat().st_size, hashed_bytes=total,
                mtime_ns=path.stat().st_mtime_ns, sha256=h.hexdigest())


datasets = [fingerprint('/dev/shm/hbf_gemm25m_base.f32', 10000000*200*4)]
for name in ['graph.u32', 'order.u32', 'inverse.u32']:
    datasets.append(fingerprint('/home/kec23008/hbf-blockgraph-2026-11-24/' + name))
models = []
for f in ['vendor/HBXim/src/physical/hbf/hbf_device.hpp',
          'vendor/HBXim/src/physical/hbf/hbf_device.cpp',
          'vendor/HBXim/src/physical/hbm/hbm_device.hpp',
          'vendor/HBXim/src/physical/hbm/hbm_device.cpp',
          'vendor/HBXim/configs/systems/server-hbm128-hbf512.cfg',
          'build/eventlab/libhbf_eventlab.a', 'build/libanns_hbm.a']:
    models.append(fingerprint(sim / f))
files = []
for name in ['backend.cu','backend.h','base_main.cu','kernels.cuh','cosim_hbxim.cpp',
             'native','libbackend.so','cosim_hbxim','queries.f32','gt.u32',
             'native_all.jsonl','baseline.jsonl','baseline_gate.json','primary.jsonl',
             'hbxim-ledger-q80-k0-r0.jsonl','navigation_audit.json','audit.json',
             'no-overlap/control0.jsonl','no-overlap/control4.jsonl']:
    files.append(fingerprint(p / name))
cmds = [['nvidia-smi','--query-gpu=index,uuid,name,driver_version,memory.total,pstate,clocks.sm,clocks.mem','--format=csv'],
        ['uname','-a'], ['g++','--version'], ['nvcc','--version']]
env = {}
for cmd in cmds:
    try:
        env[' '.join(cmd)] = subprocess.check_output(cmd, stderr=subprocess.STDOUT).decode()
    except Exception as e:
        env[' '.join(cmd)] = str(e)
(p/'provenance.json').write_text(json.dumps(dict(datasets=datasets,models=models,files=files,environment=env),indent=2))
print('Saved provenance.json', flush=True)
