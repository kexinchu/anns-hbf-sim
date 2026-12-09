import json,gzip,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from simulator import *
D=Path(__file__).resolve().parent;R=D.parent
vp=np.load(R/'hnsw-layout-diagnosis/objective_long_0.npy');pb=np.load(R/'hnsw-layout-diagnosis/objective_long_0_banks.npy')
val=json.load(gzip.open(D/'validation_causal.json.gz','rt'))
def evaluate(task):
 spec,n=task
 policy,k,b,skip=spec
 rows=[replay_query(q,vp,pb,Config(host_cache_pages=0,skip_resident_prefetch=skip),policy=policy,candidate_k=k,budget=b) for q in val[:n]]
 return dict(spec=spec,n=n,summary=summarize(rows))
specs=[(p,k,b,s) for p in ['ordinary','rank'] for k in [8] for b in [32,64,128] for s in [False,True]]
with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('fork')) as pool:
 screen=list(pool.map(evaluate,[(s,32) for s in specs]))
(D/'host0_tuned_screen.json').write_text(json.dumps(screen,indent=2))
finalists=[]
for family in ['ordinary','rank']:
 finalists.extend(sorted([x for x in screen if x['spec'][0]==family],key=lambda x:x['summary']['time_us'])[:2])
with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('fork')) as pool:
 full=list(pool.map(evaluate,[(x['spec'],128) for x in finalists]))
(D/'host0_tuned_validation.json').write_text(json.dumps(full,indent=2))
selected={family:min([x for x in full if x['spec'][0]==family],key=lambda x:x['summary']['time_us']) for family in ['ordinary','rank']}
(D/'host0_tuned_frozen.json').write_text(json.dumps(selected,indent=2))
holdout=json.load(gzip.open(D/'holdout_causal.json.gz','rt'))[:256]
selected['ordinary_matched64']={'spec':('ordinary',8,64,False)}
out={}
for family,x in selected.items():
 policy,k,b,skip=x['spec']
 rows=[replay_query(q,vp,pb,Config(host_cache_pages=0,skip_resident_prefetch=skip),policy=policy,candidate_k=k,budget=b) for q in holdout]
 out[family]=dict(spec=x['spec'],summary=summarize(rows),rows=rows)
 print(family,out[family]['spec'],out[family]['summary']['time_us'],flush=True)
(D/'host0_tuned_holdout.json').write_text(json.dumps(out,indent=2))
a=np.array([x['time_us'] for x in out['ordinary']['rows']]);b=np.array([x['time_us'] for x in out['rank']['rows']]);diff=a-b
rng=np.random.default_rng(20261117);bs=diff[rng.integers(0,len(diff),size=(10000,len(diff)))].mean(axis=1)
report=dict(queries=256,ordinary_minus_rank_us=float(diff.mean()),ci95=np.quantile(bs,[.025,.975]).tolist(),relative_gain=float(diff.mean()/a.mean()))
(D/'host0_tuned_comparison.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
