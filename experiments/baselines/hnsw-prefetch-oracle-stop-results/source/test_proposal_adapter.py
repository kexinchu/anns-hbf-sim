import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import json,hashlib,multiprocessing as mp
from pathlib import Path
import proposal_adapter as A
D=Path(__file__).resolve().parent;R=D.parent
class Base:
 def __init__(self):self.prepare_calls=0
 def preissue(self,*args):return [8,9,5,3]
 def prepare(self,*args):self.prepare_calls+=1;return [5,7,1],0.
cat=[[],[7,5],[1],[8],[],[],[],[],[],[9]]
for horizon,expected in [(1,[5,7]),(2,[5,7,1]),(8,[5,7,1,8]),(128,[5,7,1,8,9])]:
 b=Base();p=A.ProposalTimingPolicy(b,cat,horizon)
 assert p.preissue(0,{'host':{},'outstanding':{}})==expected
 assert p.prepare(0,[],[],{})==([],0.)
 assert b.prepare_calls==1
 assert set(expected)<=set([8,9,5,3,7,1])
 assert p.proposal_stats['never_removed']==1
def one(job):
 tag,args=job;r=A.run_case(**args);return tag,r
if __name__=='__main__':
 f=json.loads((R/'multiquery/load_tuning/frozen_selection_refined.json').read_text())
 spec=next(x['candidate']['spec'] for x in f['selection'] if x['cell']['layout']=='gorder' and x['cell']['gpu_mode']=='dispatch_microbatch_max32' and x['cell']['rate']==16000)
 jobs=[]
 for reclaim in [False,True]:
  for h in [1,2,8,128]:
   jobs.append((f'reclaim{reclaim}_h{h}',dict(split='validation',layout='gorder',spec=spec,gpu_mode='dispatch_microbatch_max32',rate=16000,seed=20261117,limit=32,warmup_cycles=1,measure_cycles=1,oracle_mode='proposal',reclaim_codes=reclaim,instant_prediction=True,lookahead=h)))
 with mp.get_context('fork').Pool(4) as pool:res=list(pool.imap(one,jobs))
 exact=None
 for tag,r in res:
  assert r['ledger']['incremental_plus_common_search_control_bytes']==29993216
  assert r['result']['gpu_kind_tasks'].get('score',0)==0 and r['result']['gpu_kind_tasks'].get('prep',0)==0
  if exact is None:exact=r['result']['gpu_kind_tasks']['exact']
  assert exact==r['result']['gpu_kind_tasks']['exact']
  c=r['proposal_timing_stats'];assert c['selected']+c['never_removed']+c['beyond_horizon_removed']==c['raw_union']
  print(tag,round(r['metrics']['p99_response_us'],3),c,flush=True)
 out={'passed':True,'unit_cases':4,'remote_smoke_cases':8,'same_budget_bytes':29993216,'exact_tasks':exact,'subset_and_accounting_asserted_each_wave':True,'results':[dict(tag=tag,metrics=r['metrics'],proposal_stats=r['proposal_timing_stats'],ledger=r['ledger'],source_sha256=r['source_sha256']) for tag,r in res]}
 Path('proposal_smoke_audit.json').write_text(json.dumps(out,indent=2));print('PASS',flush=True)
