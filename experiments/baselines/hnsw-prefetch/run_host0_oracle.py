import json,gzip,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from simulator import *
from oracle_policies import *
D=Path(__file__).resolve().parent;R=D.parent
vp=np.load(R/'hnsw-layout-diagnosis/objective_long_0.npy');pb=np.load(R/'hnsw-layout-diagnosis/objective_long_0_banks.npy')
val=json.load(gzip.open(D/'validation_causal.json.gz','rt'));c=Config(host_cache_pages=0,skip_resident_prefetch=True)
def evaluate(spec):
 h,b=spec
 rows=[replay_query(q,vp,pb,c,policy=make_future_policy(q,vp,h),budget=b) for q in val[:32]]
 return dict(horizon=h,budget=b,summary=summarize(rows))
with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('fork')) as pool:results=list(pool.map(evaluate,[(h,b) for h in [4,None] for b in [32,64,128]]))
(D/'host0_oracle_validation.json').write_text(json.dumps(results,indent=2))
best=min(results,key=lambda x:x['summary']['time_us']);best['selection_queries']=32
(D/'host0_oracle_frozen.json').write_text(json.dumps(best,indent=2))
holdout=json.load(gzip.open(D/'holdout_causal.json.gz','rt'))[:256]
rows=[replay_query(q,vp,pb,c,policy=make_future_policy(q,vp,best['horizon']),budget=best['budget']) for q in holdout]
lbs=[relaxed_cold_lower_bound(q,vp,pb,c) for q in holdout]
assert all(r['time_us']>=l['lower_bound_us']-1e-9 for r,l in zip(rows,lbs))
none=[replay_query(q,vp,pb,c,policy='none') for q in holdout]
p=json.load(open(D/'host0_tuned_holdout.json'))['ordinary']['summary']['time_us'];t0=summarize(none)['time_us'];w=summarize(rows)['time_us'];lb=float(np.mean([x['lower_bound_us'] for x in lbs]));delta=t0-p
out=dict(config=best,summary=summarize(rows),rows=rows,lower_bounds=lbs,none_summary=summarize(none),capture=dict(T0=t0,P=p,W=w,L=lb,delta=delta,lower=delta/(t0-lb),upper=min(1,delta/(t0-w))))
(D/'host0_oracle_holdout.json').write_text(json.dumps(out,indent=2));print(out['capture'],flush=True)
