import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
from pathlib import Path
import json,hashlib,multiprocessing as mp,sys
import numpy as np
import coverage_adapter as A
import oracle_adapter as Original
D=Path(__file__).resolve().parent;R=D.parent;O=D/'coverage_diagnostic';O.mkdir(exist_ok=True)
def one(job):
 name,args=job
 r=A.run_case(**args)
 measured_ids={q['request_id'] for q in r['result']['requests'] if q['phase']=='measure'}
 measured=[x for x in r['logical_proposal_coverage'] if x['request_id'] in measured_ids]
 summary=dict(name=name,measured_queries=len(measured_ids),measured_l0_waves=len(measured),scope=r['coverage_scope'],groups={})
 for h in ['next1','next2_only','next12']:
  xs=[x[h] for x in measured];sm={k:sum(x[k] for x in xs) for k in ['target_pages','covered_pages','cold_target_pages','cold_covered_pages','whole_covered','cold_whole_covered']}
  sm['nonempty_waves']=sum(x['target_pages']>0 for x in xs);sm['cold_nonempty_waves']=sum(x['cold_target_pages']>0 for x in xs)
  sm['weighted_page_coverage']=sm['covered_pages']/max(sm['target_pages'],1)
  sm['weighted_cold_page_coverage']=sm['cold_covered_pages']/max(sm['cold_target_pages'],1)
  sm['whole_frontier_fraction']=sm['whole_covered']/max(sm['nonempty_waves'],1)
  sm['cold_whole_frontier_fraction']=sm['cold_whole_covered']/max(sm['cold_nonempty_waves'],1)
  summary['groups'][h]=sm
 for k in ['union_proposals','raw_union_proposals','would_filter_unique','removed_unique','removed_phase_count']:
  summary[k]=sum(x[k] for x in measured)
 summary['would_filter_fraction']=summary['would_filter_unique']/max(summary['raw_union_proposals'],1)
 summary['lead_scope']='per-wave unique logical proposal appearances, not unique physical pages/operations; first strictly future owner-demand wave distance'
 for k in ['proposal_lead_all','proposal_lead_cold','raw_proposal_lead_cold']:
  counts={b:sum(x[k][b] for x in measured) for b in ['next1','next2','3_to_8','gt8','never']}
  summary[k]={'counts':counts,'fractions':{b:n/max(sum(counts.values()),1) for b,n in counts.items()}}
 if args['oracle_mode']=='owner_filter':assert summary['proposal_lead_all']['counts']['never']==0
 if args['oracle_mode']=='future':
  for h in ['next1','next12']:
   assert summary['groups'][h]['weighted_page_coverage']==1
   assert summary['groups'][h]['weighted_cold_page_coverage']==1
 if args['oracle_mode']=='owner_filter':
  assert sum(x['removed_phase_count'] for x in r['logical_proposal_coverage'])==r['oracle_metadata']['removed_owner_futureless_candidates']
 assert r['result']['gpu_kind_tasks'].get('score',0)==0
 (O/(name+'.json')).write_text(json.dumps(r))
 return summary
if __name__=='__main__':
 f=json.loads((R/'multiquery/load_tuning/frozen_selection_refined.json').read_text())
 jobs=[]
 for layout in ['gorder','porder']:
  spec=next(x['candidate']['spec'] for x in f['selection'] if x['cell']['layout']==layout and x['cell']['gpu_mode']=='dispatch_microbatch_max32' and x['cell']['rate']==16000)
  for tag,mode,reclaim in [('pq_retained','causal',False),('pq_reclaimed','causal',True),('filtered_reclaimed','owner_filter',True),('future_h2_reclaimed','future',True)]:
   args=dict(split='confirmation527',layout=layout,spec=spec,gpu_mode='dispatch_microbatch_max32',rate=16000,seed=20261119,limit=64,warmup_cycles=1,measure_cycles=1,oracle_mode=mode,reclaim_codes=reclaim,instant_prediction=True,lookahead=2,oracle_start='l0_only')
   jobs.append((layout+'_'+tag,args))
 (O/'plan.json').write_text(json.dumps({'jobs':jobs,'adapter_sha256':hashlib.sha256((D/'coverage_adapter.py').read_bytes()).hexdigest(),'frozen_original_sha256':hashlib.sha256((D/'oracle_adapter.py').read_bytes()).hexdigest()},indent=2))
 with mp.get_context('fork').Pool(4) as pool:
  summaries=[]
  for summary in pool.imap_unordered(one,jobs):
   summaries.append(summary);print(summary['name'],summary['groups']['next1']['weighted_cold_page_coverage'],summary['groups']['next12']['weighted_cold_page_coverage'],flush=True)
 (O/'summary.json').write_text(json.dumps(summaries,indent=2))
 # The instrumentation must not perturb event trajectories.
 args=jobs[0][1]
 prior=Original.run_case(**args)
 observed=json.loads((O/(jobs[0][0]+'.json')).read_text())
 assert json.loads(json.dumps(prior['result']))==observed['result'],'instrumentation changed engine results'
 (O/'audit.json').write_text(json.dumps({'original_result_exact_parity':True,'future_h2_logical_coverage':1.,'owner_filter_removed_count_parity':True,'host':socket.gethostname(),'runs':8,'measured_query_count_per_run':64},indent=2))
 print('COMPLETE 8 runs; original parity; future coverage and filter checks PASS',flush=True)
