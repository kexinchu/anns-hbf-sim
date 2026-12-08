"""Bounded low-priority paired10M integration replay. Never invokes GPU."""
import json,subprocess,time,concurrent.futures,hashlib,os,signal,shutil
import numpy as np
from trace_io import P,read_trace
from small_validation import validate
assert json.loads((P/'data/independent_audit.json').read_text())['pass_']
out=P/'runs';out.mkdir(exist_ok=True)
tags=[f'{m}_w4{s}' for m in 'ABC' for s in ['', '_lo','_hi']]+[f'{m}_w16' for m in 'ABC']
brackets=['A_w4_lo','A_w4','B_w4','B_w4_hi','C_w4_lo','C_w4']
jobs=[(tag,1,1,1) for tag in tags]+[(tag,8,1,1) for tag in brackets+['A_w4_hi']]+[(f'{m}_w4',1,ov,sc) for m in 'ABC' for ov,sc in [(0,1),(1,4)]]
manifest=dict(query_indices=list(range(8)),single_query_index=0,jobs=jobs,workers=6,frames=32,cache_MiB=256,source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [P/'replay',P/'replay.cpp',P/'costs.txt',P/'gpu_costs.py',P/'gpu_costs.json',P/'PROTOCOL.md']})
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
def PathExists(pid):
 try:
  os.kill(pid,0);return True
 except ProcessLookupError:return False
def run(spec):
 tag,b,ov,sc=spec;name=f'{tag}_b{b}_o{ov}_s{sc}';dest=out/name;dest.mkdir(exist_ok=True);paths=(P/'data'/f'{tag}.list').read_text().splitlines()[:b];(dest/'traces.list').write_text('\n'.join(paths)+'\n');invpath=P/'data'/('train_paths.inv' if tag[0]=='C' else 'graph_bnp.inv');args=[str(P/'replay'),str(dest/'traces.list'),str(invpath),str(dest/'result.jsonl'),str(dest/'ledger.jsonl'),str(b),'32',str(ov),str(P/'costs.txt'),'2720000',str(sc),'256'];(dest/'command.json').write_text(json.dumps(args))
 if (dest/'PASS.json').exists():return name
 assert shutil.disk_usage(out).free>2*1024**3,'output storage headroom below2GiB'
 print('START',name,flush=True);start=time.time()
 pidfile=dest/'adopt_pid.txt'
 if pidfile.exists():
  pid=int(pidfile.read_text());deadline=time.time()+3600
  try:os.kill(pid,signal.SIGCONT)
  except ProcessLookupError:pass
  while PathExists(pid):
   assert time.time()<deadline,'adopted replay timeout'
   time.sleep(2)
 else:
  with (dest/'stderr.log').open('w') as f:r=subprocess.run(['nice','-n','19']+args,stdout=f,stderr=f,timeout=3600)
  assert r.returncode==0,(name,r.returncode)
 assert (dest/'result.jsonl').read_text().splitlines()[-1].startswith('{"summary":true'),name
 traces=[read_trace(p) for p in paths];inv=np.memmap(invpath,'u4',mode='r');events=(json.loads(s) for s in (dest/'ledger.jsonl').open());validate(events,traces,inv,32,256<<20)
 (dest/'PASS.json').write_text(json.dumps(dict(pass_=True,ledger_verified=True,wall=time.time()-start,queries=b)))
 print('PASS',name,time.time()-start,flush=True);return name
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
 for name in pool.map(run,jobs):pass
(out/'COMPLETE.json').write_text(json.dumps(dict(pass_=True,jobs=len(jobs))))
