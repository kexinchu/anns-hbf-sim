import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import json,csv
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;R=D.parent;M=R/'multiquery';O=D/'report';O.mkdir(exist_ok=True)
plan=json.loads((D/'study/frozen_test_plan.json').read_text());labels=list(plan['labels'])
extra=D/'study/h2_controls_frozen_plan.json'
if extra.exists():labels+=json.loads(extra.read_text())['labels']
for extra_name in ['free_retune/frozen_test_plan.json','proposal_study/frozen_test_plan.json']:
 ep=D/extra_name
 if ep.exists():labels+=json.loads(ep.read_text())['labels']
rows=[];complete_keys=set();grouped={}
def consume(label,c,closed,path):
 r=json.loads(path.read_text());m=r['metrics'];g=r['result']['global'];q=r['result']['requests'];n=len(q)
 seed=r['stream_metadata']['seed'];mode=r.get('oracle_metadata',{})
 if mode.get('instant_prediction') or mode.get('mode') in ['future','no_hbf']:assert r['result']['gpu_kind_tasks'].get('score',0)==0 and r['result']['gpu_kind_tasks'].get('prep',0)==0
 x=dict(label=label,layout=c['layout'],rate=c['rate'],seed=seed,closed=closed,**m,raw_cache_pages=r['cache_plan']['total_cache_pages'],pin_fraction=r['cache_plan']['pin_fraction'],senses_per_request=g.get('senses',0)/n,unused_per_request=g.get('globally_unused_prefetch',0)/n,other_use_per_request=g.get('owner_unused_but_other_used_prefetch',0)/n,source_file=str(path),oracle_start=mode.get('oracle_start'),lookahead=mode.get('lookahead'),total_accounted_budget=r['ledger']['incremental_plus_common_search_control_bytes'])
 hist=r['result']['gpu_batch_histogram'];pairs=[(int(k.split(':')[1]),v) for k,v in hist.items() if k.startswith('exact:')]
 x['exact_mean_batch']=sum(b*v for b,v in pairs)/max(1,sum(v for b,v in pairs))
 x['score_tasks']=r['result']['gpu_kind_tasks'].get('score',0)
 if not closed:
  dur=m['measurement_duration_us'];x['bank_busy_fraction']=g.get('measurement_busy_sense_us',0)/dur/256;x['gpu_busy_fraction']=g.get('measurement_gpu_busy_us',0)/dur
 rows.append(x);grouped.setdefault((x['layout'],x['rate'],label,closed),[]).append(x)
for lab in labels:
 p=D/lab.get('rows_dir','study/rows')/(lab['key']+'.json')
 if p.exists():consume(lab['label'],lab['cell'],lab['closed'],p);complete_keys.add(lab['key'])
for layout in ['gorder','porder']:
 for rate in [1000,16000,24000]:
  c=dict(layout=layout,rate=rate)
  for method,label in [('ordinary','ordinary'),('candidate','actual_pq')]:
   for seed in [20261119,20261120]:
    p=M/'confirmation_load'/f'{layout}_dispatch_microbatch_max32_{rate}_{method}_{seed}.json';consume(label,c,False,p)
    if rate==24000:
     p=M/'confirmation_load'/f'{layout}_dispatch_microbatch_max32_closed_{method}_{seed}.json';consume(label,c,True,p)
keys=sorted(set().union(*(x.keys() for x in rows)))
with (O/'per_seed.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
agg=[]
for key,rs in grouped.items():
 if len(rs)!=2:continue
 a=dict(zip(['layout','rate','label','closed'],key));a['seeds']=[r['seed'] for r in rs]
 for k in keys:
  vals=[r[k] for r in rs if k in r]
  if vals and all(isinstance(v,(float,int)) and not isinstance(v,bool) for v in vals):a[k]=float(np.mean(vals))
 a['stability']=[r.get('stability_classification','closed') for r in rs]
 agg.append(a)
(O/'aggregate.json').write_text(json.dumps(agg,indent=2))
lines=['# Conditional oracle results','','Partial status: '+str(len(complete_keys))+' / '+str(len(set(x['key'] for x in labels)))+' unique new runs. Means across paired arrival seeds; latency in us.','']
order=['ordinary','actual_pq','old_zero_execution','code_all','reclaim_all','code_filter','reclaim_filter','instant_retuned_code','proposal_oracle_code','proposal_oracle_reclaim','future_h1','future_h2','future_best','h2_code_selected_start','h2_reclaim_opposite_start','h2_code_opposite_start','no_hbf']
for layout in ['gorder','porder']:
 for rate in [1000,16000,24000]:
  lines += [f'## {layout} @ {rate}','','|Variant|QPS|Mean us|p95 us|p99 us|Sense/q|Unused/q|Cache pages|Exact batch|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
  for label in order:
   rr=[a for a in agg if a['layout']==layout and a['rate']==rate and a['label']==label and not a['closed']]
   if rr:
    a=rr[0];lines.append('|'+ '|'.join([label]+[f'{a[k]:.2f}' for k in ['completed_qps','mean_response_us','p95_response_us','p99_response_us','senses_per_request','unused_per_request','raw_cache_pages','exact_mean_batch']])+'|')
  lines+=['']
lines+=['## Closed-loop capacity','','|Layout|Variant|QPS|Active mean us|Active p99 us|','|---|---|---:|---:|---:|']
for layout in ['gorder','porder']:
 for label in order:
  rr=[a for a in agg if a['layout']==layout and a['label']==label and a['closed']]
  if rr:
   a=rr[0];lines.append(f"|{layout}|{label}|{a['completed_qps']:.2f}|{a['mean_active_latency_us']:.2f}|{a['p99_active_latency_us']:.2f}|")
(O/'TABLES.md').write_text('\n'.join(lines))
print('ready',len(complete_keys),'/',len(set(x['key'] for x in labels)))
