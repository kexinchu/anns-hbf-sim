import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import json,time,multiprocessing as mp,hashlib
from pathlib import Path
import run_oracle_study as T
D=Path(__file__).resolve().parent;O=D/'proposal_study';O.mkdir(exist_ok=True);(O/'rows').mkdir(exist_ok=True)
def one(a):
 k=T.identity(a);p=O/'rows'/(k+'.json')
 if p.exists():r=json.loads(p.read_text())
 else:r=run_case(**a);T.save(p,r)
 return k,dict(args=a,metrics=r['metrics'],rows_file=str(p))
def batch(jobs,label):
 out={};jobs={T.identity(a):a for a in jobs}
 with mp.get_context('fork').Pool(16) as pool:
  for i,(k,r) in enumerate(pool.imap_unordered(one,jobs.values()),1):
   out[k]=r
   if i%8==0:print(label,i,len(jobs),flush=True)
 T.save(O/(label+'_index.json'),out);return out
if __name__=='__main__':
 while not (D/'PROPOSAL_FROZEN.json').exists() or not (D/'free_retune/frozen_selection.json').exists():time.sleep(5)
 marker=json.loads((D/'PROPOSAL_FROZEN.json').read_text());sha=hashlib.sha256((D/'proposal_adapter.py').read_bytes()).hexdigest();assert sha in json.dumps(marker)
 from proposal_adapter import run_case
 refs=json.loads((D/'free_retune/frozen_selection.json').read_text());jobs=[]
 T.save(O/'protocol.json',dict(adapter_sha256=sha,created_epoch=time.time(),scope='Use strongest validation-selected instant-free PQ specs; only reorder/filter within each current PQ proposal union. Joint before-window target selection oracle, not arbitrary missing-target oracle. Retain/reclaim code as separate conditional resource intervention.'))
 for rec in refs:
  base=rec['best']['args']
  for h in [1,2,8,128]:
   for reclaim in [False,True]:
    jobs.append(dict(base,oracle_mode='proposal',instant_prediction=True,lookahead=h,reclaim_codes=reclaim,seed=20261117,limit=32,oracle_start='l0_only'))
 T.save(O/'screen_plan.json',jobs);scr=batch(jobs,'screen');jobs=[]
 for rec in refs:
  c=rec['cell']
  for reclaim in [False,True]:
   rr=T.rank([r for r in scr.values() if r['args']['layout']==c['layout'] and r['args']['rate']==c['rate'] and r['args']['reclaim_codes']==reclaim])
   for x in rr[:2]:
    for seed in [20261117,20261118]:jobs.append(dict(x['args'],seed=seed,limit=256))
 T.save(O/'full_plan.json',jobs);ff=batch(jobs,'full');sel=[];jobs={};labels=[]
 for rec in refs:
  c=rec['cell']
  for reclaim in [False,True]:
   rr=T.rank([r for r in ff.values() if r['args']['layout']==c['layout'] and r['args']['rate']==c['rate'] and r['args']['reclaim_codes']==reclaim]);best=rr[0];sel.append(dict(cell=c,reclaim=reclaim,best=best))
   label='proposal_oracle_'+('reclaim' if reclaim else 'code')
   for seed in [20261119,20261120]:
    a=dict(best['args'],split='confirmation527',limit=None,seed=seed,measure_cycles=4);k=T.identity(a);jobs[k]=a;labels.append(dict(label=label,cell=c,closed=False,key=k,rows_dir='proposal_study/rows'))
    if c['rate']==24000:
     a=dict(a,closed_loop=True,rate=1,measure_cycles=2);k=T.identity(a);jobs[k]=a;labels.append(dict(label=label,cell=c,closed=True,key=k,rows_dir='proposal_study/rows'))
 T.save(O/'frozen_selection.json',sel);T.save(O/'frozen_test_plan.json',dict(labels=labels,jobs=jobs,created_epoch=time.time()))
 print('FROZEN TEST',len(jobs),flush=True);batch(list(jobs.values()),'test')
 assert hashlib.sha256((D/'proposal_adapter.py').read_bytes()).hexdigest()==sha
 print('COMPLETE',flush=True)
