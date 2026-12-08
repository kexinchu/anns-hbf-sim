"""Remote metadata-only draft builder; never executes evaluation or authorizes it."""
from pathlib import Path
import hashlib,json,os,socket
assert socket.gethostname()=='kexin-server'
R=Path('/home/kexin/ivf-shared-layout-2026-11-18');O=R/'resident6';D=O/'bank_fit_1917_v1';B=O/'geometry_native1917_v1/adapter'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
# A missing or unsuccessful terminal stops before completed fit artifacts are opened.
t=read(D/'terminal.json');assert t['complete'] is True and t['returncode']==0 and t['reason'] is None
proc=read(D/'process.json')
for pid in (proc['pid'],proc['wrapper_pid']):assert not Path(f'/proc/{pid}').exists(),'Wait for terminal processes; do not restart'
fpath=O/'bank_fit_1917_root_freeze_v1.json';assert sha(fpath)=='a0a099335b06fabb01850d87f064ed801a7e39855c3a95cb549f9f85c2b3b73b';F=read(fpath)
c=read(D/'fit/complete.json');assert c['complete'] is True and t['fit_complete_sha256']==sha(D/'fit/complete.json') and c['freeze_sha256']==t['freeze_sha256']==sha(fpath)
assert c['source_sha256']==F['sources'] and c['input_sha256']==F['inputs']
for n,h in F['sources'].items():assert sha(R/n)==h
for p,h in F['inputs'].items():assert sha(p)==h
assert sha(D/'fit/trained_directory.u32')==c['directory_sha256'] and sha(D/'fit/compact_frozen.json')==c['compact_frozen_sha256']
sources=dict(F['sources']);sources['audit_eval_bank_1b_frozen.py']='754d3ed76be524bcf39ced974d4da9d2e964cc6822d3141ebf5710f9aca556af';sources['legacy_simulate.py']='bb12dea9e2b842c150ea4350d5e7cff528cdcdc63eb663357ee623f704103fc3'
for n,h in sources.items():assert sha(R/n)==h
paths=dict(fit_freeze=fpath,fit_terminal=D/'terminal.json',fit_complete=D/'fit/complete.json',compact=D/'fit/compact_frozen.json',directory=D/'fit/trained_directory.u32',b_complete=B/'complete.json',b_launch=B/'launch_manifest.json',b_audit=B/'independent_audit_v1/summary.json',membership=Path(F['paths']['membership']),inventory=Path(F['paths']['inventory']),preflight=Path(F['paths']['preflight']),csr_offsets=B/'query_offsets.u64',csr_ids=B/'query_ids.u32',csr_pages=B/'coorder_pages.u64',csr_masks=B/'coorder_masks.u64',query_journal=B/'queries.jsonl',layout=Path('/data/bigann1b-gate/imi-layout.npz'),legacy_model=R/'legacy_simulate.py',original_trace_dir=O/'ordinary_serving_sample64_6_custom_v1')
assert all(str(p)==F['paths'][k] for k,p in paths.items() if k in F['paths'])
audit=read(paths['b_audit']);assert audit['complete'] and audit['adapter_complete_sha256']==sha(paths['b_complete'])
inputs={str(p):sha(p) for k,p in paths.items() if k!='original_trace_dir'}
out=O/'bank_fit_1917_audit_eval_v1';assert not out.exists()
freeze=dict(authorized_audit_eval=False,sources=sources,inputs=inputs,paths={k:str(v) for k,v in paths.items()},output=str(out),builder_sha256=sha(__file__),limits=dict(cpu_threads=1,address_space_bytes=16*1024**3,wall_seconds=7200),scope='Independent completed-fit audit then fixed64 development cold fullpage replay. No new training, candidates, GPU, physical rewrite or E2E.')
p=O/'bank_fit_1917_audit_eval_draft_freeze_v1.json'
with p.open('x') as f:json.dump(freeze,f,indent=2);f.flush();os.fsync(f.fileno())
fd=os.open(p.parent,os.O_RDONLY)
try:os.fsync(fd)
finally:os.close(fd)
print(json.dumps(dict(path=str(p),sha256=sha(p),authorized=False)))
