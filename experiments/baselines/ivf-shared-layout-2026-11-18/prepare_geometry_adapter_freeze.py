"""Remote metadata-only Stage-B draft; never authorizes or launches an adapter."""
from pathlib import Path
import hashlib,json,os,socket
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6';B=Path('/data/bigann1b-gate')
C=O/'geometry_native1917_v1/construction';N=O/'native_training1917_v1'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()
def load(p):return json.loads(p.read_text())
# No construction payload/index is opened before all three terminal gates.
terminal=O/'geometry_native1917_watchdog_v1/terminal.json'
t=load(terminal);assert t['complete'] and t['returncode']==0 and t['reason'] is None
c=load(C/'complete.json');assert c['complete']
a=load(C/'independent_audit_v1/summary.json');assert a['complete']
assert a['construction_complete_sha256']==sha(C/'complete.json')
assert all(a[k] for k in ['all_cell_bijections_and_offsets','all_cell_forward_inverse_hashes','all_cache_matches'])
assert a['inverse_file_sha256']==c['inverse_file_sha256']
assert sha(C/'contract.json')==c['contract_sha256'] and sha(C/'index.npz')==c['index_sha256']
sources={
 'adapt_geometry_native1917.py':'556a524aeaa2f79f2327aea023c07d252a284967eb1afab859ad30d11055d14d',
 'run_geometry_adapter.py':'5fe761742fb50e5ce70157176dc312af866fa8ea0b7a3d94a9d1e3833cc5a329',
 'geometry_qualified16.py':'6a2317426731127810a618483ceed2adc0f20d74c71fcb72887e0eb856232190',
 'legacy_simulate.py':'bb12dea9e2b842c150ea4350d5e7cff528cdcdc63eb663357ee623f704103fc3'}
for name,h in sources.items():assert sha(R/name)==h
af=O/'geometry_native1917_construction_root_freeze_v1.json'
nf=O/'native_training1917_root_freeze_v1.json'
assert sha(af)=='837da265f6962b3bf310ac4273c92679ec28094a05abf24dcedb238c83f0c267'
assert sha(nf)=='040e5ece423434ea912a8f69cd0c127af1eb3c62b10c7cfed6d5139f3ae1a78b'
inputs=[C/'complete.json',C/'contract.json',C/'index.npz',C/'independent_audit_v1/summary.json',O/'geometry_native1917_preflight.json',O/'training1917_membership_v1/manifest.json',N/'complete.json',N/'independent_artifact_audit.json',N/'parity.json',N/'rows.jsonl',nf,O/'native_confirmation/results.json',O/'full6_complete_audit.json',O/'pq8x6_centroids_canonical.npy',B/'imi-layout.npz',B/'imi-centers.npz',af,terminal]
m=load(inputs[5]);assert len(m['train_query_ids'])==1917 and len(m['uniform64'])==64 and len(set(m['train_query_ids']+m['uniform64']))==1981
assert load(N/'complete.json')['complete'] and load(N/'independent_artifact_audit.json')['complete']
assert not (O/'geometry_native1917_v1/adapter').exists()
assert not (O/'geometry_native1917_adapter_watchdog_v1').exists()
F=dict(authorized_adapter=False,wall_seconds=21600,train_raw_quality=False,eval_queries=64,source_sha256=sources,input_sha256={str(p):sha(p) for p in inputs},builder_sha256=sha(Path(__file__)),limits=dict(cpu_threads=1,address_space_bytes=16*1024**3,rss_bytes=16*1024**3,artifact_bytes=32*1024**3),scope='Virtual coordered selection and ordered page CSR. Training no rawquality. All fixed64 are development evaluation; no new confirmation, bank fit, physical rewrite or E2E. Only root may derive an authorized execution freeze.')
out=O/'geometry_native1917_adapter_draft_freeze_v1.json'
with out.open('x') as f:json.dump(F,f,indent=2);f.flush();os.fsync(f.fileno())
fd=os.open(out.parent,os.O_RDONLY)
try:os.fsync(fd)
finally:os.close(fd)
print(json.dumps(dict(path=str(out),sha256=sha(out),authorized=False),indent=2))
