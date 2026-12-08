import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import json,itertools,multiprocessing as mp,time
from pathlib import Path
import run_oracle_study as T
D=Path(__file__).resolve().parent;O=D/'free_retune';O.mkdir(exist_ok=True)
def run(jobs,label):
 unique={T.identity(a):a for a in jobs};out={}
 with mp.get_context('fork').Pool(32) as pool:
  for i,(k,r) in enumerate(pool.imap_unordered(T.one,unique.values()),1):
   out[k]=r
   if i%16==0:print(label,i,len(unique),flush=True)
 T.save(O/(label+'_index.json'),out);return out
if __name__=='__main__':
 f=json.loads((D.parent/'multiquery/load_tuning/frozen_selection_refined.json').read_text());cells=[x for x in f['selection'] if x['cell']['gpu_mode']=='dispatch_microbatch_max32']
 protocol=dict(scope='retune genuine instantaneous zero GPU prediction cost with PQ code retained, validation only selection; same total memory and physical HBF resources; include top4/8 as free-ranking oracle, not measured native kernel configurations',created_epoch=time.time(),grid=dict(pre=[0,1],top=[1,2],post=[0,1],window=[32,128],skip_ready=[False,True],no_gate=[False,True]),refinement='top2 screen: single-axis top4/8,pre4,post4,pin.5/.75; keep previous original and top3 candidates',validation_seeds=[20261117,20261118],test_seeds=[20261119,20261120])
 T.save(O/'protocol.json',protocol)
 jobs=[]
 for rec in cells:
  c=rec['cell'];base=rec['candidate']['spec']
  for pre,n,post,w,skip,ng in itertools.product([0,1],[1,2],[0,1],[32,128],[False,True],[False,True]):
   s=dict(base,pre_queue_k=pre,new_k=n,queue_k=post,ready_queue_k=post,budget=w,skip_ready_frontier=skip,no_gate=ng,gate=1.,pin_fraction=0.)
   jobs.append(dict(split='validation',layout=c['layout'],spec=s,gpu_mode=c['gpu_mode'],rate=c['rate'],seed=20261117,limit=32,warmup_cycles=1,measure_cycles=2,oracle_mode='causal',reclaim_codes=False,instant_prediction=True))
  for x in [rec['candidate']]+rec['candidate_alternatives'][:3]:
   jobs.append(dict(split='validation',layout=c['layout'],spec=x['spec'],gpu_mode=c['gpu_mode'],rate=c['rate'],seed=20261117,limit=32,warmup_cycles=1,measure_cycles=2,oracle_mode='causal',reclaim_codes=False,instant_prediction=True))
 T.save(O/'screen_plan.json',jobs);scr=run(jobs,'screen')
 more=[]
 for rec in cells:
  c=rec['cell'];rr=T.rank([r for r in scr.values() if r['args']['layout']==c['layout'] and r['args']['rate']==c['rate']])
  for x in rr[:2]:
   for field,values in [('new_k',[4,8]),('pre_queue_k',[4]),('queue_k',[4]),('pin_fraction',[.5,.75])]:
    for v in values:
     a=dict(x['args']);s=dict(a['spec']);s[field]=v
     if field=='queue_k':s['ready_queue_k']=v
     if field=='new_k':s['budget']=128
     a['spec']=s;more.append(a)
 T.save(O/'refinement_plan.json',more);scr.update(run(more,'refine'))
 full=[]
 for rec in cells:
  c=rec['cell'];rr=T.rank([r for r in scr.values() if r['args']['layout']==c['layout'] and r['args']['rate']==c['rate']])
  choices=[x['args'] for x in rr[:3]]
  original=next(r['args'] for r in scr.values() if r['args']['layout']==c['layout'] and r['args']['rate']==c['rate'] and r['args']['spec']==rec['candidate']['spec']);choices.append(original)
  for a in choices:
   for seed in [20261117,20261118]:full.append(dict(a,seed=seed,limit=256))
 T.save(O/'full_plan.json',full);ff=run(full,'full')
 selections=[];test={};labels=[]
 for rec in cells:
  c=rec['cell'];rr=T.rank([r for r in ff.values() if r['args']['layout']==c['layout'] and r['args']['rate']==c['rate']]);best=rr[0];selections.append(dict(cell=c,best=best,alternatives=rr[1:]))
  for seed in [20261119,20261120]:
   a=dict(best['args'],split='confirmation527',seed=seed,limit=None,measure_cycles=4);k=T.identity(a);test[k]=a;labels.append(dict(label='instant_retuned_code',cell=c,closed=False,key=k))
   if c['rate']==24000:
    a=dict(a,closed_loop=True,rate=1,measure_cycles=2);k=T.identity(a);test[k]=a;labels.append(dict(label='instant_retuned_code',cell=c,closed=True,key=k))
 T.save(O/'frozen_selection.json',selections);T.save(O/'frozen_test_plan.json',dict(jobs=test,labels=labels,created_epoch=time.time()))
 print('FROZEN TEST',len(test),flush=True);run(list(test.values()),'test');print('COMPLETE',flush=True)
