"""Metadata-only draft; no GPU imports, query values, new candidates, or fitting."""
import hashlib,json,os,socket
from pathlib import Path
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6';B=Path('/data/bigann1b-gate')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while x:=f.read(8*1024**2):h.update(x)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
def stat(p):
 s=p.stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,inode=s.st_ino,device=s.st_dev)
sources=['partial_adc_fixed6.py','extract_partial_adc64.py','run_partial_adc64.py',
 'adaptive_native_producer.py','bounded_select.py','tiled_select.py','radix_select.py']
oldpath=O/'ordinary_serving_sample64_6_custom_v1/results.json'
paritypath=O/'native_training1917_v1/parity.json'
routepath=O/'validation2000_routes.npz'
inputs=[oldpath,paritypath,routepath,O/'full6_complete_audit.json',O/'full_pq8x6_complete.json',
 O/'pq8x6_centroids_canonical.npy',B/'imi-layout.npz',B/'imi-centers.npz',
 O/'native_training1917_v1/complete.json',O/'native_training1917_v1/independent_artifact_audit.json']
old=read(oldpath);parity=read(paritypath)
assert old['complete'] and parity['complete']
qids=old['config']['qids'];assert len(qids)==len(set(qids))==64
assert read(O/'native_training1917_v1/complete.json')['complete']
assert read(O/'native_training1917_v1/independent_artifact_audit.json')['complete']
import numpy as np
layout=np.load(B/'imi-layout.npz');counts=layout['counts'];routes=np.load(routepath)
assert np.array_equal(routes['query_ids'],np.arange(2000))
ns={q:int(counts[routes['probes'][q]].sum()) for q in qids};assert min(ns.values())>=100000
sample=[sorted(qids,key=lambda q:(ns[q],q))[i] for i in (0,9,18,27,36,45,54,63)]
refs={str(oldpath.parent/f'q{q}_pass{rep}.npz'):sha(oldpath.parent/f'q{q}_pass{rep}.npz') for q in qids for rep in range(3)}
observed=[O/f'full_pq8x6_file{d}.bin' for d in (0,1)]+[B/'query.bin',O/'pq8x6_centroids_canonical.npy',B/'imi-layout.npz',B/'imi-centers.npz',routepath]
F=dict(authorized=False,query_ids=qids,cpu_reference_query_ids=sample,
 source_sha256={n:sha(R/n) for n in sources},input_sha256={str(p):sha(p) for p in inputs},
 reference_sha256=refs,observed_input_stats={str(p):stat(p) for p in observed},
 environment=old['config']['environment'],
 policy=dict(depths=[4,6,8],r_values=[20000,50000,100000],
 subsets={'4':[0,1,4,5],'6':[0,1,2,4,5,6],'8':list(range(8))},bits=6,rmax=100000,
 arena='global_317_cell_bound_full_only',passes=3,
 cache_policy='256MiB_buffer_write_before_each_call_not_proven_DRAM_cold'),
 limits=dict(wall_seconds=3600,host_rss_bytes=12*1024**3,output_bytes=2*1024**3),
 routed_n=ns,global_max_n=int(np.sort(counts)[-317:].sum()),
 scope='Previously exposed uniform64 exploratory fixed-index strength screen; no fresh cohort; no raw/HBF/E2E timing.')
out=O/'partial_adc64_draft_freeze_v1.json';assert not out.exists()
with out.open('x') as f:json.dump(F,f,indent=2);f.flush();os.fsync(f.fileno())
print(json.dumps(dict(path=str(out),sha256=sha(out),query_count=64,cpu_samples=sample)))
