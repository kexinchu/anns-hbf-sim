"""Source-only draft builder. Metadata reads only; no rewrite, query or sample raw read."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import argparse,hashlib,json,shutil,socket
from pathlib import Path
import numpy as np
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6';C=O/'geometry_native1917_v1/construction';L=Path('/data/bigann1b-gate/imi-layout.npz')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while x:=f.read(8*1024**2):h.update(x)
 return h.hexdigest()
def load(p):return json.loads(p.read_text())
ap=argparse.ArgumentParser();ap.add_argument('--reviewed-auditor-sha256',required=True);a=ap.parse_args()
auditor=R/'audit_geometry_full1b.py';assert len(a.reviewed_auditor_sha256)==64 and sha(auditor)==a.reviewed_auditor_sha256
sources={'rewrite_geometry_full1b.py':'9238300640c45611f259ac104979deb97b0a1e7fa88e490b37c7934240351421','run_geometry_full1b.py':'f1298c47b27a7bf16358adb2090907045fbbd318be644197bfdbb8f8cd276c89','geometry_1b_q1793.py':'a8b9d6a7f3b681ed092959b9bf6f221553630467b225d3da60b9ad9e6515e94a'}
for n,h in sources.items():assert sha(R/n)==h
c=load(C/'complete.json');aud=load(C/'independent_audit_v1/summary.json');term=load(O/'geometry_native1917_watchdog_v1/terminal.json')
assert c['complete'] and aud['complete'] and term['complete'] and term['returncode']==0 and term['reason'] is None
assert aud['construction_complete_sha256']==sha(C/'complete.json')
assert all(aud[k] for k in ['all_cell_bijections_and_offsets','all_cell_forward_inverse_hashes','all_cache_matches'])
assert sha(C/'index.npz')==c['index_sha256'] and sha(C/'contract.json')==c['contract_sha256']
assert sha(L)=='f8edc5d3e0b3eed3af6a2124960dfa880564e25b2b0e2d055ab942277e92b51c'
with np.load(L) as z:counts=z['counts']
with np.load(C/'index.npz') as z:cached=z['cells'];assert np.array_equal(z['counts'],counts[cached])
assert counts.shape==(1048576,) and counts.sum()==1000000000 and counts[cached].sum()==813115327
mask=np.zeros(len(counts),dtype='?');mask[cached]=True;rng=np.random.default_rng(20261129)
samples=dict(seed=20261129,missing_cells=list(map(int,rng.choice(np.flatnonzero((~mask)&(counts>0)),16,replace=False))),cached_cells=list(map(int,rng.choice(np.flatnonzero(mask&(counts>0)),16,replace=False))))
inputs=[L,C/'complete.json',C/'contract.json',C/'index.npz',C/'independent_audit_v1/summary.json',O/'full6_complete_audit.json',O/'geometry_native1917_watchdog_v1/terminal.json',auditor]
ca=load(O/'full6_complete_audit.json');assert ca['exact_parity'] is True and ca['immutable_sources_pass'] is True and ca['sampled_cells']==256
raw=[Path('/data/bigann1b-gate/imi-runs/cells.bin'),Path('/home/kexin/bigann1b-imi-runs/cells.bin')];codes=[O/f'full_pq8x6_file{d}.bin' for d in (0,1)]
expected=sum(p.stat().st_size for p in raw+codes)+4_000_000_000
assert expected==144217478144 and shutil.disk_usage(O).free>=expected+16*1024**3
assert not (O/'geometry_full1b_v1').exists() and not (O/'geometry_full1b_watchdog_v1').exists()
F=dict(authorized_rewrite=False,wall_seconds=21600,source_sha256=sources,input_sha256={str(p):sha(p) for p in inputs},independent_samples=samples,limits=dict(cpu_threads=1,address_space_bytes=16*1024**3,rss_bytes=16*1024**3,artifact_bytes=200_000_000_000,disk_reserve_bytes=16*1024**3),minimum_mem_available_bytes=18*1024**3,builder_sha256=sha(Path(__file__)),auditor_sha256=a.reviewed_auditor_sha256,expected_payload_bytes=expected,home_free_bytes_snapshot=shutil.disk_usage(O).free,scope='Unauthorized full1B physical rewrite draft only. No sample raw reads. Root must review bank-fit virtual results and authorize before a unique launch; no automatic authorization.')
out=O/'geometry_full1b_draft_freeze_v1.json'
with out.open('x') as f:json.dump(F,f,indent=2);f.flush();os.fsync(f.fileno())
fd=os.open(out.parent,os.O_RDONLY)
try:os.fsync(fd)
finally:os.close(fd)
print(json.dumps(dict(path=str(out),sha256=sha(out),authorized=False,independent_samples=samples),indent=2))
