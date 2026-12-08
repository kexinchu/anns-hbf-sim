import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import json,hashlib,time,multiprocessing as mp,os
from pathlib import Path
from oracle_adapter import run_case
D=Path(__file__).resolve().parent;R=D.parent;M=R/'multiquery'
OUT=D/'study';OUT.mkdir(exist_ok=True)
def save(p,x):
 t=Path(str(p)+'.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
def identity(args):return hashlib.sha256(json.dumps(args,sort_keys=True).encode()).hexdigest()
def one(args):
 k=identity(args);p=OUT/'rows'/(k+'.json')
 if p.exists():r=json.loads(p.read_text())
 else:
  r=run_case(**args);save(p,r)
 return k,dict(args=args,metrics=r['metrics'],cache_plan=r['cache_plan'],oracle_metadata=r['oracle_metadata'],rows_file=str(p),wall_seconds=r['wall_seconds'])
def batch(jobs,label):
 unique={identity(a):a for a in jobs};rows={}
 with mp.get_context('fork').Pool(32) as pool:
  for i,(k,r) in enumerate(pool.imap_unordered(one,unique.values()),1):
   rows[k]=r
   if i%8==0:print(label,i,len(unique),flush=True)
 save(OUT/(label+'_index.json'),rows);return rows
def rank(items):
 groups={}
 for r in items:
  a=dict(r['args']);a.pop('seed');groups.setdefault(json.dumps(a,sort_keys=True),[]).append(r)
 out=[]
 for rs in groups.values():
  out.append(dict(args=rs[0]['args'],overloaded=sum(x['metrics']['nonstationary'] for x in rs),p99=sum(x['metrics']['p99_response_us'] for x in rs)/len(rs),mean=sum(x['metrics']['mean_response_us'] for x in rs)/len(rs),seeds=[x['args']['seed'] for x in rs]))
 return sorted(out,key=lambda x:(bool(x['overloaded']),x['p99'],x['mean']))
if __name__=='__main__':
 while not (D/'ADAPTER_FROZEN.json').exists():time.sleep(5)
 actual=hashlib.sha256((D/'oracle_adapter.py').read_bytes()).hexdigest()
 marker=json.loads((D/'ADAPTER_FROZEN.json').read_text())
 assert actual in json.dumps(marker)
 (OUT/'rows').mkdir(exist_ok=True)
 f=json.loads((M/'load_tuning/frozen_selection_refined.json').read_text())
 cells=[x for x in f['selection'] if x['cell']['gpu_mode']=='dispatch_microbatch_max32']
 protocol=dict(adapter_sha256=actual,frozen_epoch=time.time(),threshold='Continue if >=5% mean/p99 or saturated QPS improvement consistently across paired seeds and both layouts in a load regime; confidence is conditional on empirical query mix and timing model. A greedy oracle replay is not a certified upper bound.',rates=[1000,16000,24000],validation_seeds=[20261117,20261118],test_seeds=[20261119,20261120],scope='same total memory 29993216B plus identical index; code reclaim deletes PQ allocations and assumes free zero-storage information; no_hbf is separate relaxed scheduling witness; original shared engine unchanged',test_cycles=4,warmup_cycles=1)
 if (OUT/'protocol.json').exists():
  prev=json.loads((OUT/'protocol.json').read_text());assert prev['adapter_sha256']==actual
 else:save(OUT/'protocol.json',protocol)
 def args(c,spec,seed,split='validation',limit=32):
  return dict(split=split,layout=c['layout'],spec=spec,gpu_mode=c['gpu_mode'],rate=c['rate'],seed=seed,limit=limit,warmup_cycles=1,measure_cycles=2,oracle_mode='future',reclaim_codes=True,instant_prediction=True,zero_prediction_cost=True)
 screen=[]
 for rec in cells:
  c=rec['cell']
  for h in [1,2,4,8]:
   for w in [32,128]:
    for start in ['l0_only','admission']:
     a=args(c,dict(rec['candidate']['spec'],budget=w,pin_fraction=0),20261117);a.update(lookahead=h,oracle_start=start);screen.append(a)
 save(OUT/'validation_screen_plan.json',screen);scr=batch(screen,'screen')
 full=[]
 for rec in cells:
  c=rec['cell'];ranked=rank([r for r in scr.values() if r['args']['layout']==c['layout'] and r['args']['rate']==c['rate']])
  choices=ranked[:2]
  for h in [1,2]:choices += [x for x in ranked if x['args']['lookahead']==h][:2]
  for x in choices:
   for seed in [20261117,20261118]:full.append(dict(x['args'],limit=256,seed=seed))
 save(OUT/'validation_full_plan.json',full);ff=batch(full,'full')
 selections=[]
 for rec in cells:
  c=rec['cell'];rr=rank([r for r in ff.values() if r['args']['layout']==c['layout'] and r['args']['rate']==c['rate']])
  selections.append(dict(cell=c,best=rr[0],h1=next(x for x in rr if x['args']['lookahead']==1),h2=next(x for x in rr if x['args']['lookahead']==2)))
 save(OUT/'frozen_future_selection.json',selections)
 jobs=[];labels=[]
 for rec,sel in zip(cells,selections):
  c=rec['cell']
  variants={}
  for reclaim in [False,True]:
   for filtered in [False,True]:
    name=('reclaim' if reclaim else 'code')+('_filter' if filtered else '_all')
    variants[name]=dict(args(c,rec['candidate']['spec'],0),oracle_mode='owner_filter' if filtered else 'causal',reclaim_codes=reclaim,instant_prediction=True)
  variants['old_zero_execution']=dict(args(c,rec['candidate']['spec'],0),oracle_mode='causal',reclaim_codes=False,instant_prediction=False)
  variants['no_hbf']=dict(args(c,dict(rec['ordinary']['spec'],pin_fraction=0),0),oracle_mode='no_hbf',reclaim_codes=True,instant_prediction=True)
  for name in ['h1','h2','best']:variants['future_'+name]=sel[name]['args']
  for name,base in variants.items():
   for seed in [20261119,20261120]:
    a=dict(base,split='confirmation527',limit=None,seed=seed,measure_cycles=4)
    jobs.append(a);labels.append(dict(label=name,cell=c,closed=False,key=identity(a)))
   if c['rate']==24000:
    for seed in [20261119,20261120]:
     a=dict(base,split='confirmation527',limit=None,seed=seed,measure_cycles=2,closed_loop=True,rate=1)
     jobs.append(a);labels.append(dict(label=name,cell=c,closed=True,key=identity(a)))
 save(OUT/'frozen_test_plan.json',dict(labels=labels,jobs={identity(a):a for a in jobs},protocol=protocol,created_epoch=time.time()))
 print('TEST FROZEN',len(labels),'labels',len(set(identity(a) for a in jobs)),'unique',flush=True)
 test=batch(jobs,'test')
 assert hashlib.sha256((D/'oracle_adapter.py').read_bytes()).hexdigest()==actual
 print('COMPLETE',len(test),flush=True)
