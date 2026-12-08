"""Complete-only metadata audit draft. Source-only until root terminal notification."""
import hashlib,json,os,socket
from pathlib import Path
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6';D=O/'geometry_full1b_v1';W=O/'geometry_full1b_watchdog_v1'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()
def load(p):return json.loads(p.read_text())
t=load(W/'terminal.json');assert t['complete'] is True and t['returncode']==0 and t['reason'] is None
p=load(W/'process.json');assert p['pid']==p['process_group']==955349
assert all(not Path(f'/proc/{pid}').exists() for pid in (955348,955349)),'Wait for both original worker and watchdog to exit'
rf=O/'geometry_full1b_root_freeze_v1.json';rh=sha(rf);assert rh=='9a58f067dd13c77bfdaf7aafeb4418d9785f5f60e96a3db2c58d85842627961e'
F=load(rf);assert F['authorized_rewrite'] is True and t['freeze_sha256']==rh
for n,h in F['source_sha256'].items():assert sha(R/n)==h
for path,h in F['input_sha256'].items():assert sha(path)==h
c=load(D/'complete.json');contract=load(D/'contract.json');assert c['complete'] is True and c['vectors']==1000000000 and c['cells']==1048576
assert sha(D/'complete.json')==t['bindings']['complete_sha256']
assert sha(D/'contract.json')==c['contract_sha256']==t['bindings']['contract_sha256'] and contract['freeze_sha256']==rh
assert c['output_sha256']==t['bindings']['output_sha256']
assert contract['independent_samples']==F['independent_samples']
ah=sha(R/'audit_geometry_full1b.py');assert ah=='7db05b21c7275c42ea14eedccdbeea1beeea63e64f665fc14f9809695b0dda02'
assert not (D/'independent_audit_v1').exists()
AF=dict(authorized_audit=False,rewrite_freeze=str(rf),rewrite_freeze_sha256=rh,source_sha256=ah,wall_seconds=7200,memory_bytes=16*1024**3,sample_payload_cap_bytes=2*1024**3,builder_sha256=sha(Path(__file__)),worker_and_wrapper_absent=[955349,955348],complete_sha256=sha(D/'complete.json'),watchdog_terminal_sha256=sha(W/'terminal.json'),independent_samples=F['independent_samples'],scope='Unauthorized audit draft;32 frozen samples only after valid completion. No query/GPU or rewrite restart.')
out=O/'geometry_full1b_audit_draft_freeze_v1.json'
with out.open('x') as f:json.dump(AF,f,indent=2);f.flush();os.fsync(f.fileno())
fd=os.open(out.parent,os.O_RDONLY)
try:os.fsync(fd)
finally:os.close(fd)
print(json.dumps(dict(path=str(out),sha256=sha(out),authorized=False),indent=2))
