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
for name in ['backend.cu','backend.h','base_main.cu','kernels.cuh','wave_merge.cuh','cosim_hbxim.cpp','merge_policy.cfg','selected_window.cfg','merge_policy_selection.json','window_selection.json',
             'native','libbackend.so','cosim_hbxim','queries.f32','gt.u32',
             'native_all.jsonl','baseline.jsonl','gate.json','primary.jsonl','merge_bench.jsonl','merge_unit_audit.json',
             'hbxim-ledger-q80-k0-r0.jsonl','navigation_audit.json','audit.json',
             'no-overlap/control0.jsonl','no-overlap/control4.jsonl','matched-window/control0.jsonl','matched-window/control4.jsonl','deferred-single/control0.jsonl','deferred-single/control4.jsonl']:
    files.append(fingerprint(p / name))
cmds = [['nvidia-smi','--query-gpu=index,uuid,name,driver_version,memory.total,pstate,clocks.sm,clocks.mem','--format=csv'],
        ['uname','-a'], ['g++','--version'], ['/usr/local/cuda/bin/nvcc','--version']]
env = {}
for cmd in cmds:
    try:
        env[' '.join(cmd)] = subprocess.check_output(cmd, stderr=subprocess.STDOUT).decode()
    except Exception as e:
        env[' '.join(cmd)] = str(e)
(p/'provenance.json').write_text(json.dumps(dict(datasets=datasets,models=models,files=files,environment=env),indent=2))
old=Path('/dev/shm/hbf-simulator-v9-20261204')
prior=json.loads((old/'provenance.json').read_text())
for group, current in [('models',models),('datasets',datasets)]:
    previous={r['path']:r for r in prior[group]}
    for r in current:
        assert r['path'] in previous and r['sha256']==previous[r['path']]['sha256'],('changed '+group,r['path'])
for name in ['queries.f32','gt.u32']:
    assert fingerprint(p/name)['sha256']==fingerprint(old/name)['sha256']
def device_config(path):
    s=path.read_text()
    hbf=s.split('hbfsim::physical::hbf::HbfConfig hc;')[1].split('hbfsim::physical::hbf::HbfDevice hbf')[0]
    hbf=hbf.replace('page_read_queue_depth_per_stack=frames','page_read_queue_depth_per_stack=2048')
    hbm=s.split('hbfsim::physical::hbm::HbmConfig mem;')[1].split('hbfsim::physical::hbm::HbmDevice hbmdevice')[0]
    import re
    return re.sub(r'\s+','',re.sub(r'//[^\n]*','',hbf+hbm))
assert device_config(p/'cosim_hbxim.cpp')==device_config(old/'cosim_hbxim.cpp'),'changed physical model config'
(p/'SAME_MODEL_AND_DATA.json').write_text(json.dumps(dict(model_sources_and_libraries_equal_v9=True,dataset_prefix_and_graph_equal_v9=True,query_and_GT_equal_v9=True,effective_physical_device_configuration_equal_v9=True,previous_physical_queue_per_stack=2048),indent=2))
print('Saved provenance.json', flush=True)
