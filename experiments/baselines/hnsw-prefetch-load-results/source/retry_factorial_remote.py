from pathlib import Path
import socket,sys,json,hashlib,multiprocessing as mp
import numpy as np
assert socket.gethostname().startswith('cloudsys')
R=Path(__file__).resolve().parent;D=R/'residual_analysis';sys.path.insert(0,str(D));sys.path.insert(0,str(R))
from hardware_factor_policy_snapshot import load_context,make_case,factor_spec
from budget import ledger,cache_plan,pinned_mask
import retry_simulator as S
import scenario_simulator as Original
CTX={};POLICIES=['ordinary','free','perfect_parent_k2','visible_page_oracle']
class Fixed:
 def __init__(self,retry):self.retry_enabled=retry
 def prepare(self,w,p,g,state):return [[1,2,6],[3,5],[]][w],0.
def checks():
 q={'demands':[[0],[4],[3,5]]};vp=np.arange(20);out={}
 for retry in [False,True]:
  r=S.replay_query(q,vp,config=S.Config(),policy=Fixed(retry),budget=2);out[str(retry)]=r
  assert r.get('max_retry_wave_admitted',0)<=2 and r.get('max_spec_outstanding',0)<=2
 assert out['True']['retry_event_issued']>0
 base=Original.replay_query(q,vp,config=Original.Config(),policy=Fixed(False),budget=2)
 for k,v in base.items():assert v==out['False'].get(k,0),(k,v,out['False'].get(k))
 (D/'retry_event_tests.json').write_text(json.dumps(out,indent=2))
def task(job):
 layout,factor,retry=job;c=CTX[layout];rows=[];parity=[]
 for qi,q in enumerate(c['queries']):
  work,p=make_case(c,qi,factor);p.retry_enabled=retry
  r=S.replay_query(work,c['vp'],c['banks'],c['config'],policy=p,budget=c['budget'])
  if not retry:
   w0,p0=make_case(c,qi,factor);ref=Original.replay_query(w0,c['vp'],c['banks'],Original.Config(**vars(c['config'])),policy=p0,budget=c['budget'])
   delta={k:(v,r.get(k,0)) for k,v in ref.items() if v!=r.get(k,0)}
   if delta:parity.append({'query_id':q['query_id'],'diff':delta})
  assert r.get('max_retry_wave_admitted',0)<=c['budget'] and r.get('max_spec_outstanding',0)<=c['budget'] and r.get('max_pending_ids',0)<=256
  r.update(p.stats);r['query_id']=q['query_id'];rows.append(r)
 result={'layout':layout,'policy':factor_spec(factor),'retry':retry,'summary':S.summarize(rows),'rows':rows,'ledger':c['ledger'],'cache_plan':c['plan'],'pending_bytes_reserved':1024,'budget':c['budget'],'baseline_original_parity_mismatches':parity if not retry else None};assert not parity,parity[:1]
 name=f'retry_{layout}_{factor}_{int(retry)}.json';(D/name).write_text(json.dumps(result,indent=2));print(name,result['summary']['time_us'],result['summary'].get('retry_event_issued',0),flush=True);return {k:v for k,v in result.items() if k!='rows'}
if __name__=='__main__':
 checks();meta=json.loads((R/'code_metadata.json').read_text())['methods']['pq8t'];meta=dict(meta,query_scratch_bytes=meta.get('query_scratch_bytes',0)+1024)
 for l in ['gorder','porder']:
  c=load_context(l,256);oldplan=c['plan'];c['ledger']=ledger(16,meta);c['plan']=cache_plan(c['ledger'],c['spec']['pin_fraction']);c['pins']=pinned_mask(np.load(R/f'{l}_train_hot_order.npy'),c['plan']['pinned_pages']);c['config']=S.Config(**dict(vars(c['config']),host_cache_pages=c['plan']['lru_pages']));CTX[l]=c;print('CACHE',l,oldplan,c['plan'],flush=True)
 manifest={'scope':'legal same-wave event-driven retry, fixedfirst256existingfresh diagnostic; originalcandidate order and address set; no future reranking; same1024B pending allocation charged to baseline and retry allpolicies','pending_rule':'snapshot first budget unique eligible IDs, excluding required/host/outstanding; at most budget total admits perwave, so no latereligible can be issued under this ordering. Reserve1024B supports256 IDs, actual budget128. Clear at nextwave/queryend. Only completion events trigger refill.','hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [D/'retry_simulator.py',D/'hardware_factor_policy_snapshot.py']},'query_ids':{l:[q['query_id'] for q in c['queries']] for l,c in CTX.items()}}
 (D/'retry_manifest.json').write_text(json.dumps(manifest,indent=2));results=[]
 with mp.get_context('fork').Pool(2) as pool:
  for result in pool.imap_unordered(task,[(l,p,r) for l in CTX for p in POLICIES for r in [False,True]]):results.append(result);(D/'retry_factorial_summary.json').write_text(json.dumps(results,indent=2))
