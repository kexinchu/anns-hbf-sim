"""SOURCE ONLY terminal/certificate-gated metadata draft. No payload read/build."""
from pathlib import Path
import hashlib,json,os,socket
import numpy as np
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident7';G=R/'resident6/geometry_full1b_v1';B=Path('/data/bigann1b-gate');AW=R/'resident6/geometry_full1b_audit_wrapper_v1';W=R/'resident6/geometry_full1b_watchdog_v1'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while x:=f.read(8*1024**2):h.update(x)
 return h.hexdigest()
def load(p):return json.loads(Path(p).read_text())
def stat(p):
 s=Path(p).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,inode=s.st_ino,device=s.st_dev)
sources={'build_geometry_pq7.py':'f900fe88957873352ad4277881b64db069b4ac1a7506875bc11883043a8378b6','run_geometry_pq7.py':'ce99b2b525849243fd899bf5457598fcc5e5bf12b16b430a15b65ccf7ccd729c','audit_geometry_pq7.py':'8940b1e4c23af419d39ab1430ddc5dee2394c9e47f72efce851f507fd3b49c34'}
for n,h in sources.items():assert sha(R/n)==h
# Terminal metadata gates precede physical index/sample metadata access.
wt=load(W/'terminal.json');at=load(AW/'terminal.json');cert=load(AW/'certificate.json')
assert wt['complete'] is True and wt['returncode']==0 and wt['reason'] is None
assert at['complete'] is True and at['returncode']==0 and at['reason'] is None
for meta in (load(W/'process.json'),load(AW/'process.json')):
 for key in ('pid','wrapper_pid'):
  if key in meta:assert not Path(f"/proc/{meta[key]}").exists()
c=load(G/'complete.json');a=load(G/'independent_audit_v1/summary.json');before=load(AW/'before.json')
assert c['complete'] is True and c['vectors']==1000000000 and a['complete'] is True
assert all(a[k] for k in ('global_output_hashes_verified','all_cell_inverse_bijections_offsets','all_cached_inverse_matches','all_padding_zero')) and len(a['sample_replays'])==32
assert cert['complete'] is True and cert['returncode']==0 and cert['before_after_equal'] is True
assert sha(AW/'terminal.json')==cert['wrapper_terminal_sha256'] and sha(AW/'before.json')==cert['before_snapshot_sha256']
assert sha(G/'complete.json')==cert['rewrite_complete_sha256']==a['rewrite_complete_sha256']==wt['bindings']['complete_sha256']==before['complete_sha256']
assert sha(G/'independent_audit_v1/summary.json')==cert['audit_summary_sha256'] and a['source_sha256']==cert['auditor_source_sha256']
assert before['strongstats']==cert['output_stats'] and before['output_sha256']==cert['output_sha256']==c['output_sha256']==wt['bindings']['output_sha256']
assert before['wrapper_freeze_sha256']==cert['wrapper_freeze_sha256']==at['wrapper_freeze_sha256'] and before['audit_freeze_sha256']==cert['audit_freeze_sha256']==a['audit_freeze_sha256']
assert {str(G/n):stat(G/n) for n in c['output_sha256']}==cert['output_stats']
assert sha(G/'index.npz')==c['index_sha256'] and sha(G/'contract.json')==c['contract_sha256']
required=[G/'complete.json',G/'contract.json',G/'index.npz',G/'independent_audit_v1/summary.json',W/'terminal.json',B/'imi-centers.npz',B/'imi-layout.npz',O/'codec_pilot_v1/complete.json',O/'codec_pilot_v1/pq8x7.faiss',O/'codec_pilot_v1/centroids_canonical.npy',AW/'certificate.json',AW/'terminal.json',AW/'before.json']
assert len(required)==13
pilot=load(O/'codec_pilot_v1/complete.json');assert pilot['complete'] is True and all(pilot['checks'].values()) and pilot['faiss_version']=='1.15.0'
assert sha(O/'codec_pilot_v1/pq8x7.faiss')==pilot['pq_file_sha256'] and sha(O/'codec_pilot_v1/centroids_canonical.npy')==pilot['canonical_file_sha256']
idx=np.load(G/'index.npz');counts=idx['counts'];layout=np.load(B/'imi-layout.npz');assert counts.shape==(1048576,) and int(counts.sum())==1000000000 and np.array_equal(counts,layout['counts'])
sampled=list(map(int,np.random.default_rng(20261130).choice(np.flatnonzero(counts>0),256,replace=False)));samplebytes=sum(int(counts[cell])*132 for cell in sampled);assert samplebytes<=4*1024**3,'Fixed sample above cap; do not resample'
assert not (O/'geometry_codes_v1').exists() and not (O/'geometry_codes_watchdog_v1').exists()
F=dict(authorized_build7=False,wall_seconds=21600,threads=4,memory_bytes=4*1024**3,output_bytes=8_000_000_000,disk_reserve_bytes=16*1024**3,faiss_version='1.15.0',sources=sources,inputs={str(p):sha(p) for p in required},independent_samples=dict(seed=20261130,cells=sampled),sample_raw_payload_bytes=samplebytes,builder_sha256=sha(__file__),scope='Metadata-only unauthorized draft. Full7B encoding requires separate root authorization, preferably after physical6B native parity sanity. No new queries, sample payloads, GPU, raw rewrite or build performed by builder.')
p=O/'geometry_codes_draft_freeze_v1.json'
with p.open('x') as f:json.dump(F,f,indent=2);f.flush();os.fsync(f.fileno())
fd=os.open(p.parent,os.O_RDONLY)
try:os.fsync(fd)
finally:os.close(fd)
print(json.dumps(dict(path=str(p),sha256=sha(p),authorized=False,sampled_cells=256,sample_raw_payload_bytes=samplebytes)))
