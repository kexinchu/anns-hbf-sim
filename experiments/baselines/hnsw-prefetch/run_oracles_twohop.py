import sys,json,gzip,time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import numpy as np
from simulator import Config,replay_query,summarize
from oracle_policies import make_future_policy,relaxed_cold_lower_bound
D=Path(__file__).resolve().parent;R=D.parent
layouts={
 'gorder':(np.load(R/'hnsw-layout-diagnosis/objective_long_0.npy'),np.load(R/'hnsw-layout-diagnosis/objective_long_0_banks.npy')),
 'porder':(np.load(R/'hnsw-layout-generalization/layouts/porder4096_strict.npy')//8,np.load(R/'hnsw-layout-generalization/layouts/porder4096_strict_banks.npy'))}
c=Config()
val=json.load(gzip.open(D/'validation_causal.json.gz','rt'))
def evaluate(task):
 name,restricted,horizon,budget=task
 vp,pb=layouts[name]
 rows=[replay_query(q,vp,pb,c,policy=make_future_policy(q,vp,horizon,restricted),budget=budget) for q in val]
 return task,summarize(rows)
extra=json.load(gzip.open(D/'validation_frontier.json.gz','rt'))
for q,e in zip(val,extra):
 assert q['query_id']==e['query_id']
 q['predictions']=[a+b for a,b in zip(q['predictions'],e['frontier_predictions'])]
results={name:{} for name in layouts};selected={name:{} for name in layouts}
tasks=[(name,r,h,b) for name in layouts for r in [True] for h in [1,4,None] for b in [8,16,32,64,128]]
with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('fork')) as pool:
 for (name,restricted,horizon,budget),summary in pool.map(evaluate,tasks):
  kind='twohop_candidate' if restricted else 'fullfuture'
  key=f'{kind}_h{horizon}_b{budget}'
  results[name][key]=summary
  print(name,key,round(summary['time_us'],3),flush=True)
  best=selected[name].get(kind)
  if best is None or summary['time_us']<best['time_us']:
   selected[name][kind]=dict(horizon=horizon,budget=budget,time_us=summary['time_us'])
  (D/'oracle_twohop_validation.json').write_text(json.dumps(results,indent=2))
(D/'oracle_twohop_frozen_selection.json').write_text(json.dumps(selected,indent=2))
# Open holdout only after persisting frozen validation selection.
holdout=json.load(gzip.open(D/'holdout_causal.json.gz','rt'))
extra=json.load(gzip.open(D/'holdout_frontier.json.gz','rt'))
for q,e in zip(holdout,extra):
 assert q['query_id']==e['query_id']
 q['predictions']=[a+b for a,b in zip(q['predictions'],e['frontier_predictions'])]
out={}
for name,(vp,pb) in layouts.items():
 out[name]={'lower_bound':[relaxed_cold_lower_bound(q,vp,pb,c) for q in holdout]}
 for kind,best in selected[name].items():
  rows=[replay_query(q,vp,pb,c,policy=make_future_policy(q,vp,best['horizon'],kind=='twohop_candidate'),budget=best['budget']) for q in holdout]
  out[name][kind]={'config':best,'summary':summarize(rows),'rows':rows}
  print('HOLDOUT',name,kind,out[name][kind]['summary']['time_us'],flush=True)
 (D/'oracle_twohop_holdout.json').write_text(json.dumps(out,indent=2))
