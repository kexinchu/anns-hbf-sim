"""Validation-only load tuning; requires an explicit final copy-cost rate plan."""
import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import argparse,json,hashlib,multiprocessing as mp,itertools,time
from pathlib import Path
from shared_adapter import run_case
D=Path(__file__).resolve().parent;R=D.parent;PLAN=None;OUT=None;RUNS={}

def key(x):return json.dumps(x,sort_keys=True,separators=(',',':'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
 t=Path(str(p)+'.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)
def base_specs(layout):
 f=json.loads((R/'candidate_final_frozen.json').read_text())['selections'][layout]
 return {fam:dict(f[fam]['spec']) for fam in ['ordinary','candidate']}
def identity(cell,spec,seed,limit):
 return key({'cell':cell,'spec':spec,'seed':seed,'limit':limit,'plan_sha256':PLAN['_sha256']})
def one(job):
 cell,spec,seed,limit=job
 result=run_case('validation',cell['layout'],spec,cell['gpu_mode'],cell['rate'],seed,limit,1,PLAN.get('measure_cycles',2),
  gpu_profile_path=PLAN['gpu_profile_path'],policy_profile_path=PLAN.get('policy_profile_path'),
  config_overrides=PLAN.get('config_overrides',{}),bootstrap_reps=0)
 return identity(*job),result

def batch(jobs,label,workers):
 pending={identity(*j):j for j in jobs if identity(*j) not in RUNS}
 if not pending:return
 with mp.get_context('fork').Pool(workers) as pool:
  for i,(k,result) in enumerate(pool.imap_unordered(one,list(pending.values())),1):
   p=OUT/'rows'/(hashlib.sha256(k.encode()).hexdigest()+'.json');save(p,result)
   RUNS[k]={'cell':json.loads(k)['cell'],'spec':result['spec'],'seed':result['stream_metadata']['seed'],'limit':json.loads(k)['limit'],'metrics':result['metrics'],'ledger':result['ledger'],'rows_file':str(p),'wall_seconds':result['wall_seconds']}
   if i%8==0:save(OUT/'runs_index.json',RUNS);print(label,i,len(pending),flush=True)
 save(OUT/'runs_index.json',RUNS)

def summaries(cell,family,limit):
 groups={}
 for r in RUNS.values():
  if r['cell']!=cell or r['limit']!=limit or (r['spec']['method']=='ordinary')!=(family=='ordinary'):continue
  groups.setdefault(key(r['spec']),[]).append(r)
 out=[]
 for sk,rows in groups.items():
  mets=[r['metrics'] for r in rows]
  out.append({'spec':rows[0]['spec'],'seeds':[r['seed'] for r in rows],'overloaded_seeds':sum(m['nonstationary'] for m in mets),'stability':[m['stability_classification'] for m in mets],
    'mean_seed_p99_response_us':sum(m['p99_response_us'] for m in mets)/len(mets),'mean_seed_mean_response_us':sum(m['mean_response_us'] for m in mets)/len(mets),'runs':rows})
 return sorted(out,key=lambda r:(bool(r['overloaded_seeds']),r['mean_seed_p99_response_us'],r['mean_seed_mean_response_us']))

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--plan',required=True);ap.add_argument('--output-prefix',default='load_tuning');ap.add_argument('--workers',type=int,default=8);a=ap.parse_args();assert 1<=a.workers<=16
 planpath=Path(a.plan).resolve();PLAN=json.loads(planpath.read_text());PLAN['_sha256']=sha(planpath)
 assert PLAN.get('validation_only') is True
 assert PLAN.get('cost_status')=='FORMAL_COPY_COST_FROZEN','no zero-copy pilot result may enter formal tuning'
 assert len(PLAN['seeds'])>=2 and PLAN['gpu_profile_sha256']==sha(PLAN['gpu_profile_path'])
 assert all(c['layout'] in ['gorder','porder'] for c in PLAN['cells'])
 OUT=D/a.output_prefix;OUT.mkdir(exist_ok=True);(OUT/'rows').mkdir(exist_ok=True)
 if (OUT/'plan.json').exists():assert json.loads((OUT/'plan.json').read_text())['_sha256']==PLAN['_sha256'],'refuse mixing results from different plans'
 if (OUT/'source_manifest.json').exists():
  previous=json.loads((OUT/'source_manifest.json').read_text())
  assert previous['engine_sha256']==sha(R/'concurrent_analysis/shared_simulator.py') and previous['adapter_sha256']==sha(D/'shared_adapter.py'),'refuse reusing results after source change'
 if (OUT/'runs_index.json').exists():RUNS.update(json.loads((OUT/'runs_index.json').read_text()))
 save(OUT/'plan.json',PLAN);save(OUT/'source_manifest.json',{'tuning_driver_sha256':sha(__file__),'adapter_sha256':sha(D/'shared_adapter.py'),'engine_sha256':sha(R/'concurrent_analysis/shared_simulator.py'),'arrivals_sha256':sha(D/'arrivals.py'),'ledger_sha256':sha(R/'shared_load_ledger.py'),'selection':'any-overload seed penalized, then mean across-seed p99 response; ambiguous retained as ambiguous; mean-opt diagnostic only','screen_queries':32,'full_queries':256,'warmup_cycles':1,'measure_cycles':PLAN.get('measure_cycles',2),'confirmation_used':False})
 seed=PLAN['seeds'][0];jobs=[]
 for c in PLAN['cells']:
  refs=base_specs(c['layout'])
  for q,w in itertools.product([0,1,4,8],[8,32,128]):
   if q==0 and w!=8:continue
   jobs.append((c,dict(refs['ordinary'],queue_k=q,budget=w,pin_fraction=.75),seed,32))
  for pre,n,w in itertools.product([0,1,4],[1,2],[8,32,128]):
   jobs.append((c,dict(refs['candidate'],pre_queue_k=pre,new_k=n,budget=w,pin_fraction=0.),seed,32))
 print('SCREEN1',len(jobs),flush=True);batch(jobs,'screen1',a.workers)
 jobs=[]
 for c in PLAN['cells']:
  for fam in ['ordinary','candidate']:
   for rec in summaries(c,fam,32)[:2]:
    for pin in [0.,.5,.75,.9]:jobs.append((c,dict(rec['spec'],pin_fraction=pin),seed,32))
  # Demand-only remains tested at every allowed pin fraction even if screen1 loses.
  ref=base_specs(c['layout'])['ordinary']
  for pin in [0.,.5,.75,.9]:jobs.append((c,dict(ref,queue_k=0,budget=8,pin_fraction=pin),seed,32))
 print('SCREEN2',len(jobs),flush=True);batch(jobs,'screen2',a.workers)
 jobs=[]
 for c in PLAN['cells']:
  for fam in ['ordinary','candidate']:
   ranked=summaries(c,fam,32);meanbest=min(ranked,key=lambda r:(bool(r['overloaded_seeds']),r['mean_seed_mean_response_us']))
   picked=[r['spec'] for r in ranked[:3]]+[meanbest['spec'],base_specs(c['layout'])[fam]]
   for s in picked:
    for se in PLAN['seeds']:jobs.append((c,s,se,256))
 print('FULL',len(jobs),flush=True);batch(jobs,'full',a.workers)
 frozen=[]
 for c in PLAN['cells']:
  rec={'cell':c}
  for fam in ['ordinary','candidate']:
   ranked=summaries(c,fam,256)
   assert all(set(r['seeds'])==set(PLAN['seeds']) for r in ranked)
   rec[fam]=ranked[0];rec[fam+'_mean_opt_diagnostic']=min(ranked,key=lambda r:(bool(r['overloaded_seeds']),r['mean_seed_mean_response_us']))
   rec[fam+'_alternatives']=ranked[1:]
  frozen.append(rec)
 original=json.loads((OUT/'source_manifest.json').read_text())
 assert original['engine_sha256']==sha(R/'concurrent_analysis/shared_simulator.py') and original['adapter_sha256']==sha(D/'shared_adapter.py'),'source drift during tuning'
 assert PLAN['gpu_profile_sha256']==sha(PLAN['gpu_profile_path']),'GPU profile drift during tuning'
 save(OUT/'frozen_selection.json',{'plan':PLAN,'source_manifest':json.loads((OUT/'source_manifest.json').read_text()),'selection':frozen,'confirmation_used':False,'created_epoch':time.time()});print('FROZEN',len(frozen),flush=True)
