import sys
sys.path.insert(0,'/home/kec23008/hbf-shape-topk-2026-11-20')
from accepted import *
exec(s)
DEST=Path('/home/kec23008/hbf-gemm-issue-2026-11-20')
cache=bind(DEST/'libcache.so');cache.set_carveout.argtypes=[C.c_int];rows=[]
def measure(policy,rep):
 global cl
 cl=libs['baseline'] if policy<0 else cache
 if policy>=0:cache.set_carveout(policy)
 ans,r=run_cut(1,False,selector=0);r.update(policy=policy,repeat=rep,**quality(ans,ref));return ans,r
for policy in [-1,25,50,75,100]:
 measure(policy,-1);rr=[]
 for rep in range(5):ans,r=measure(policy,rep);rows.append(r);rr.append(r)
 print(policy,np.mean([r['wall_ms'] for r in rr]),np.mean([r['stages_ms']['gemm'] for r in rr]),flush=True)
DEST.joinpath('cache_tuning.json').write_text(json.dumps(rows,indent=2));best=min([25,50,75,100],key=lambda x:np.mean([r['wall_ms'] for r in rows if r['policy']==x]));DEST.joinpath('cache_chosen.json').write_text(json.dumps(dict(policy=best)))
final=[]
for rep in range(12):
 for policy in ([-1,best] if rep%2==0 else [best,-1]):
  ans,r=measure(policy,rep);final.append(r);np.save(DEST/('cache_answers_'+str(policy)+'.npy'),ans)
 DEST.joinpath('cache_results.json').write_text(json.dumps(final,indent=2));print('paired',rep,[(r['policy'],r['wall_ms']) for r in final[-2:]],flush=True)
print('COMPLETE',flush=True)
