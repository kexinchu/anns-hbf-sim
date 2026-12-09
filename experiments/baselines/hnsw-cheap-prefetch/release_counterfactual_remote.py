import socket,sys,json,multiprocessing as mp
from pathlib import Path
import numpy as np
assert socket.gethostname().startswith('cloudsys')
R=Path(__file__).resolve().parent;D=R/'residual_analysis';sys.path.insert(0,str(D));sys.path.insert(0,str(R))
from hardware_factor_policy_snapshot import load_context,make_case
from scenario_simulator import replay_query,summarize
class ReleasePolicy:
 def __init__(self,base):self.base=base;self.exact_scored_this_wave=0;self.extra_pages=0;self.legal_advance_additions=0;self.next_visible_total=0;self.legal_next_visible=0
 def prepare(self,wi,pages,groups,state):
  current,cost=self.base.prepare(wi,pages,groups,state);q=self.base.q;vp=self.base.vp;pins=self.base.pins;future=self.base.future_pages[wi]
  if wi+1>=len(q['demands']):return current,cost
  nextvis={int(vp[v]) for g in q['predictions'][wi+1]+q['frontier_predictions'][wi+1] for v in g if not pins[vp[v]]}
  currentvis={int(vp[v]) for g in q['predictions'][wi]+q['frontier_predictions'][wi] for v in g if not pins[vp[v]]}
  nextfuture=self.base.future_pages[wi+1]
  legal=nextvis&currentvis&set(nextfuture);self.legal_next_visible+=len(legal);self.next_visible_total+=len(nextvis&set(nextfuture));assert legal<=set(current)
  self.legal_advance_additions+=len(legal-set(current))
  candidates=set(current)|(nextvis&set(future));self.extra_pages+=len(candidates-set(current))
  return sorted(candidates,key=lambda p:future[p]),cost

def run(layout):
 c=load_context(layout,256);rows=[]
 for qi,q in enumerate(c['queries']):
  work,base=make_case(c,qi,'visible_page_oracle');p=ReleasePolicy(base);r=replay_query(work,c['vp'],c['banks'],c['config'],policy=p,budget=c['budget']);r.update(query_id=q['query_id'],illegal_exposure_candidate_pages=p.extra_pages,legal_advance_new_candidates=p.legal_advance_additions,next_wave_future_relevant_pages=p.next_visible_total,next_wave_already_visible_pages=p.legal_next_visible);rows.append(r)
 ref=json.loads((D/f'hardware_{layout}_visible_page_oracle_real.json').read_text());a=np.array([r['time_us'] for r in ref['rows']]);b=np.array([r['time_us'] for r in rows]);delta=a-b;ix=np.random.default_rng(20261119).integers(0,256,(10000,256));result={'scope':'illegal one-wave address exposure relaxation: current controller can inspect next-wave neighbor addresses; retains sense2.72/link/banks/slots/window/commonexact. Not deployable, and greedy admission means not a proved mathematical lower bound. Legal advancement of next-wave future-relevant pages already visible now adds zero candidates to current visible-page oracle.','layout':layout,'summary':summarize(rows),'rows':rows,'current_visible_us':float(a.mean()),'gain_us':float(delta.mean()),'paired95_us':np.quantile(delta[ix].mean(axis=1),[.025,.975]).tolist(),'ledger':c['ledger'],'cache_plan':c['plan']};(D/f'release_{layout}.json').write_text(json.dumps(result,indent=2));print(layout,{k:v for k,v in result.items() if k in ['gain_us','paired95_us','current_visible_us','summary']},flush=True)
if __name__=='__main__':
 with mp.get_context('fork').Pool(2) as p:p.map(run,['gorder','porder'])
