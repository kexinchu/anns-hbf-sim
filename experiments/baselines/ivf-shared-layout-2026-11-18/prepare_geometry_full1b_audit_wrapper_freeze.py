"""Source-only complete-gated wrapper draft; requires separately root-authorized audit freeze."""
import argparse,hashlib,json,os,socket
from pathlib import Path
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6';D=O/'geometry_full1b_v1';W=O/'geometry_full1b_watchdog_v1'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()
def load(p):return json.loads(Path(p).read_text())
ap=argparse.ArgumentParser();ap.add_argument('--authorized-audit-freeze',required=True,type=Path);args=ap.parse_args()
sources={'prepare_geometry_full1b_audit_freeze.py':'06946a16a6c5a70624aacf5f81a4bf1fe5f09a9843b1573f286e849fe572d930','run_geometry_full1b_audit_certified.py':'4d9827cdfb6ae76c8540455e78b1e4bdcd12259b2b8cb756cbb5aa474fdb9280','audit_geometry_full1b.py':'7db05b21c7275c42ea14eedccdbeea1beeea63e64f665fc14f9809695b0dda02'}
for n,h in sources.items():assert sha(R/n)==h
t=load(W/'terminal.json');assert t['complete'] is True and t['returncode']==0 and t['reason'] is None
assert all(not Path(f'/proc/{pid}').exists() for pid in (955348,955349))
process=load(W/'process.json');assert process['pid']==process['process_group']==955349
draft=O/'geometry_full1b_audit_draft_freeze_v1.json';base=load(draft);assert base['authorized_audit'] is False
AF=load(args.authorized_audit_freeze);assert AF['authorized_audit'] is True
assert AF['parent_draft_sha256']==sha(draft)
for k,v in base.items():
 if k!='authorized_audit':assert AF[k]==v,'root audit derivation changed reviewed contract'
assert AF['rewrite_freeze_sha256']=='9a58f067dd13c77bfdaf7aafeb4418d9785f5f60e96a3db2c58d85842627961e'
assert sha(AF['rewrite_freeze'])==AF['rewrite_freeze_sha256']==t['freeze_sha256']
assert AF['source_sha256']==sources['audit_geometry_full1b.py'] and AF['wall_seconds']==7200 and AF['memory_bytes']==16*1024**3 and AF['sample_payload_cap_bytes']==2*1024**3
ch=sha(D/'complete.json');c=load(D/'complete.json');assert c['complete'] is True and c['vectors']==1000000000
assert ch==t['bindings']['complete_sha256']==AF['complete_sha256']
assert sha(W/'terminal.json')==AF['watchdog_terminal_sha256']
assert c['output_sha256']==t['bindings']['output_sha256']
assert not (O/'geometry_full1b_audit_wrapper_v1').exists() and not (D/'independent_audit_v1').exists()
F=dict(authorized_audit_wrapper=False,wall_seconds=7200,memory_bytes=16*1024**3,wrapper_sha256=sources['run_geometry_full1b_audit_certified.py'],auditor_sha256=sources['audit_geometry_full1b.py'],audit_freeze=str(args.authorized_audit_freeze.resolve()),audit_freeze_sha256=sha(args.authorized_audit_freeze),audit_draft_sha256=sha(draft),rewrite_complete_sha256=ch,watchdog_terminal_sha256=sha(W/'terminal.json'),builder_sha256=sha(Path(__file__)),reviewed_source_sha256=sources,scope='Unauthorized wrapper draft; root must authorize once. Frozen auditor untouched,16GiB7200s,32 predeclared cells, five-output strongstat certificate, no query/GPU/rewrite.')
out=O/'geometry_full1b_audit_wrapper_draft_freeze_v1.json'
with out.open('x') as f:json.dump(F,f,indent=2);f.flush();os.fsync(f.fileno())
fd=os.open(out.parent,os.O_RDONLY)
try:os.fsync(fd)
finally:os.close(fd)
print(json.dumps(dict(path=str(out),sha256=sha(out),authorized=False),indent=2))
