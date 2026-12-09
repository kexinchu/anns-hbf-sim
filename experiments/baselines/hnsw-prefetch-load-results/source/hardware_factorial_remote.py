from pathlib import Path
import socket,sys,json,hashlib,multiprocessing as mp,time
assert socket.gethostname().startswith('cloudsys')
R=Path(__file__).resolve().parent;D=R/'residual_analysis';sys.path.insert(0,str(D));sys.path.insert(0,str(R))
from conditional_factors import load_context,make_case,factor_spec
import hardware_simulator as H
import scenario_simulator as Original
CTX={};POLICIES=['ordinary','free','perfect_parent_k2','visible_page_oracle'];HARDWARE=[('real',False,2),('infinite_slots',False,1000000),('parallel_sense_2slots',True,2),('parallel_sense_infinite_slots',True,1000000)]
def job(task):
 layout,factor,label,parallel,slots=task;c=CTX[layout];cfg=H.Config(**dict(vars(c['config']),parallel_bank_sense=parallel,slots=slots));rows=[];parity=[]
 for qi,q in enumerate(c['queries']):
  work,policy=make_case(c,qi,factor);r=H.replay_query(work,c['vp'],c['banks'],cfg,policy=policy,budget=c['budget'])
  if label=='real':
   work0,p0=make_case(c,qi,factor);ref=Original.replay_query(work0,c['vp'],c['banks'],c['config'],policy=p0,budget=c['budget'])
   differences={k:(r.get(k,0),ref.get(k,0)) for k in set(r)|set(ref) if r.get(k,0)!=ref.get(k,0)}
   if differences:parity.append({'query_id':q['query_id'],'diff':differences})
  r.update(policy.stats);r['query_id']=q['query_id'];rows.append(r)
 result=dict(layout=layout,factor=factor_spec(factor),hardware=label,config=vars(cfg),ledger=c['ledger'],cache_plan=c['plan'],budget=c['budget'],summary=H.summarize(rows),rows=rows,original_scenario_parity_mismatches=parity if label=='real' else None)
 name=f'hardware_{layout}_{factor}_{label}.json';(D/name).write_text(json.dumps(result,indent=2));assert not parity,(name,parity[:1]);print(name,result['summary']['time_us'],flush=True);return {k:v for k,v in result.items() if k!='rows'}
if __name__=='__main__':
 for layout in ['gorder','porder']:CTX[layout]=load_context(layout,256)
 manifest={'host':socket.gethostname(),'scope':'exploratory diagnostic on fixed first256 existing fresh queries; not new confirmation','query_ids':{l:[q['query_id'] for q in c['queries']] for l,c in CTX.items()},'policy_scope':'same16MiB PQ8t cache ledger, host/pins/window/sharedchannels/credits/commonexact; allfour policies free address-selection cost','counterfactuals':'parallel same-bank senses and infinite bank slots violate physical hardware; retain2.72us sense and fullpage link; not deployment options','source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [D/'hardware_simulator.py',D/'conditional_factors.py',R/'gpu_cost_profile_optimized_frozen.json']}}
 (D/'hardware_manifest.json').write_text(json.dumps(manifest,indent=2));tasks=[(l,f,*h) for l in CTX for f in POLICIES for h in HARDWARE];results=[]
 with mp.get_context('fork').Pool(2) as pool:
  for r in pool.imap_unordered(job,tasks):
   results.append(r);(D/'hardware_factorial_summary.json').write_text(json.dumps(results,indent=2))
