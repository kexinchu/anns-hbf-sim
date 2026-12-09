"""Finite 64-query parameter screen, then full512 validation of chosen quality gate."""
import os
os.environ['NVIDIA_TF32_OVERRIDE']='0'
import argparse,json,hashlib
from pathlib import Path
import numpy as np,cupy as cp
from engine_cached import Search,fbin
p=argparse.ArgumentParser();p.add_argument('--export',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gt',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);cp.get_default_memory_pool().set_limit(size=8*1024**3-128*1024**2)
s=Search(a.export,'/home/kec23008/ANNS-Data/LAION10M/base.10M.fbin','FUNCTIONAL');q=fbin('/home/kec23008/ANNS-Data/LAION10M/query.10k.fbin');gt=np.load(a.gt,mmap_mode='r')
grid=[('A',dict(nprobe=n)) for n in (896,1408)]+[('B',dict(parent_probes=p,child_probes=c)) for p,c in ((32,32),(32,64),(64,64))]+[('C',dict(min_probes=m,max_probes=x,initial=512,step=448,stable=(1 if x==1408 else 2))) for m,x in ((512,1408),(960,1408),(1408,2048))];rows=[];frozen={}
def run_case(kind,params,count,prefix):
 s.begin_rep();rr=[]
 for lo in range(0,count,32):
  ans,dist,cand,r=s.search(np.ascontiguousarray(q[lo:lo+32]),kind,R=2048,**params);rec=np.array([len(set(x)&set(y[:10]))/10 for x,y in zip(ans,gt[lo:lo+32])]);r.update(lo=lo,recall_mean=float(rec.mean()));rr.append(r);np.savez(a.out/f'{prefix}_q{lo}.npz',ids=ans,distances=dist,candidates=cand,recall=rec)
 row=dict(kind=kind,params=params,queries=count,recall_mean=float(np.mean([r['recall_mean'] for r in rr])),mean_gpu_event_ms=float(np.mean([r['gpu_event_envelopes_ms'] for r in rr])),mean_harness_ms=float(np.mean([r['harness_wall_ms'] for r in rr])),windows=rr);print(json.dumps({k:v for k,v in row.items() if k!='windows'}),flush=True);return row
for i,(kind,params) in enumerate(grid):
 rows.append(run_case(kind,params,64,f'screen{i}'));(a.out/'screen.json').write_text(json.dumps(rows,indent=2))
for kind in ('A','B','C'):
 candidates=sorted([r for r in rows if r['kind']==kind and r['recall_mean']>=.96],key=lambda r:r['mean_gpu_event_ms']);valid=[]
 for j,choice in enumerate(candidates):
  r=run_case(kind,choice['params'],512,f'validate_{kind}_{j}');valid.append(r);(a.out/f'validation_{kind}.json').write_text(json.dumps(valid,indent=2))
  if r['recall_mean']>=.96:frozen[kind]=dict(params=choice['params'],R=2048,recall_tune512=r['recall_mean'],mean_gpu_event_ms=r['mean_gpu_event_ms']);break
 if kind not in frozen:frozen[kind]=dict(infeasible=True,reason='No finite screened configuration meets full512 mean recall >= .96')
 (a.out/'frozen.json').write_text(json.dumps(frozen,indent=2))
(a.out/'complete.json').write_text(json.dumps(dict(complete=True,queries_tune='0:512',screen='0:64 subset of tune',selection='Finite 64-query screen then fastest measured event-envelope candidate >= .96, full512 validation; no intrinsic optimality claim',frozen=frozen),indent=2))
