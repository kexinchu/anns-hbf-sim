"""CPU-only event replay, six nice workers, calibration-only selection."""
import json,math,hashlib,subprocess,concurrent.futures,shutil,time,os
from pathlib import Path
import numpy as np
from trace_io import P,read_trace
from small_events import validate

def main():
 assert json.loads((P/'data/validation.json').read_text())['pass_']
 fit=json.loads((P/'gpu/fit.json').read_text());validation=json.loads((P/'gpu/validation.json').read_text());control=json.loads((P/'gpu/control_pipeline.json').read_text())
 assert validation['pipeline_accepted'] and control['pipeline_gate']['accepted'] and control['control_gate']['accepted']
 dispatch=[];cost=[]
 for kind,shapes in [('S',range(1,97)),('M',[2**i for i in range(5,13)])]:
  names=sorted({r['kernel'] for r in fit if r['kind']==kind and validation['groups'][kind+':'+r['kernel']]['accepted']})
  for n in shapes:
   options=[]
   for name in names:
    rows=sorted([r for r in fit if r['kind']==kind and r['kernel']==name],key=lambda r:r['n']);assert rows[0]['n']<=n<=rows[-1]['n'];ns=float(np.interp(n,[r['n'] for r in rows],[r['ns'] for r in rows]));options.append((ns,name))
   ns,name=min(options);cost.append(f'{kind} {n} {math.ceil(ns*1000)}\n');dispatch.append(dict(kind=kind,n=n,kernel=name,ns=ns))
 for r in control['control_fit']:cost.append(f"C {r['n']} {math.ceil(r['ns']*1000)}\n")
 (P/'costs.txt').write_text(''.join(cost));(P/'dispatch.json').write_text(json.dumps(dispatch,indent=2))
 out=P/'runs';out.mkdir(exist_ok=True)
 manifest=dict(workers=6,frames=32,cache_MiB=256,concurrency=8,HBF_sense_ps=2720000,GPU_shared_streams=1,quality_target=.955,widths=[4,16],tiles=[8,32],hashes={f:hashlib.sha256((P/f).read_bytes()).hexdigest() for f in ['replay','replay.cpp','costs.txt','data/frozen.json','data/validation.json','gpu/fit.json','gpu/validation.json','gpu/control_pipeline.json','run_tuning.py','small_events.py','CONTRACT.md']})
 mh=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest();mf=out/'manifest.json'
 if mf.exists():assert json.loads(mf.read_text())==manifest,'manifest changed'
 else:mf.write_text(json.dumps(manifest,indent=2))
 def run(job):
  split,tag,tile=job;name=f'{split}_{tag}_t{tile}';dest=out/name;dest.mkdir(exist_ok=True)
  if (dest/'PASS.json').exists():
   p=json.loads((dest/'PASS.json').read_text());assert p['manifest_sha256']==mh;return p
  assert shutil.disk_usage(P).free>2*1024**3
  paths=(P/'data'/split/f'{tag}.list').read_text().splitlines();assert len(paths)==8
  invpath=P/'data'/('train_paths.inv' if tag.startswith('C_') else 'graph_bnp.inv')
  cmd=[str(P/'replay'),str(P/'data'/split/f'{tag}.list'),str(invpath),str(dest/'result.jsonl'),str(dest/'ledger.jsonl'),'8','32','1',str(P/'costs.txt'),'2720000','1','256',str(tile)]
  (dest/'command.json').write_text(json.dumps(cmd));print('START',name,flush=True);start=time.time()
  with (dest/'stderr.log').open('w') as f:r=subprocess.run(['nice','-n','19']+cmd,stdout=f,stderr=f,timeout=5400)
  assert r.returncode==0,(name,r.returncode)
  records=[json.loads(l) for l in (dest/'result.jsonl').read_text().splitlines()];assert records[-1]['summary'] and len(records)==9
  traces=[read_trace(p) for p in paths];inv=np.memmap(invpath,'u4',mode='r');events=[json.loads(l) for l in (dest/'ledger.jsonl').open()]
  # Independent V1 checker and V2 admission checker both consume events.
  validate(events,traces,inv,32,256<<20)
  assert records[-1]['HBM_write_bytes']==sum(r['pages'] for r in records[:-1])*4096
  scorecalls=len({e['t'] for e in events if e['event']=='score_start'})
  p=dict(pass_=True,manifest_sha256=mh,name=name,split=split,tag=tag,tile=tile,mean_response_ps=float(np.mean([r['response_ps'] for r in records[:-1]])),score_kernel_calls=scorecalls,ledger_verified=True,wall=time.time()-start)
  (dest/'PASS.json').write_text(json.dumps(p,indent=2));print('PASS',name,p['wall'],flush=True);return p
 def execute(jobs):
  # Submit only six jobs at a time: failures cannot leave a large queued matrix.
  results=[]
  with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
   for i in range(0,len(jobs),6):
    futures=[pool.submit(run,j) for j in jobs[i:i+6]]
    results.extend(f.result() for f in futures)
  return results
 cal=execute([('cal',f'{mode}_w{w}',t) for mode in ['A','Ac','B','C'] for w in [4,16] for t in [8,32]])
 selected={m:min([r for r in cal if r['tag'].split('_')[0]==m],key=lambda r:r['mean_response_ps']) for m in ['A','Ac','B','C']}
 (out/'selected.json').write_text(json.dumps(selected,indent=2));print('SELECTED',json.dumps({m:(r['tag'],r['tile']) for m,r in selected.items()}),flush=True)
 quality=json.loads((P/'data/quality.json').read_text());jobs=[];brackets={}
 for m,s in selected.items():
  curve=[r for r in quality if r['tag'] in [s['tag']+suffix for suffix in ['_lo','','_hi']]]
  lo=max((r for r in curve if r['recall']<=.955),key=lambda r:r['recall']);hi=min((r for r in curve if r['recall']>=.955),key=lambda r:r['recall']);alpha=0 if hi['recall']==lo['recall'] else (.955-lo['recall'])/(hi['recall']-lo['recall']);brackets[m]=dict(lower=lo,upper=hi,upper_weight=alpha,tile=s['tile'])
  jobs.extend(('test',r['tag'],s['tile']) for r in [lo,hi])
 (out/'brackets.json').write_text(json.dumps(brackets,indent=2));execute(list(dict.fromkeys(jobs)))
 (out/'COMPLETE.json').write_text(json.dumps(dict(pass_=True,manifest_sha256=mh,calibration_cases=len(cal),test_cases=len(set(jobs)),conditional_simulation=True,physical_HBF_calibrated=False)))
if __name__=='__main__':main()
