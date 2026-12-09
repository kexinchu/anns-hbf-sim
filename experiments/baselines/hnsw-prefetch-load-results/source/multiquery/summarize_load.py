import socket
assert socket.gethostname().startswith(('cloudsys','kexin-server'))
import json,csv,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;OUT=D/'confirmation_load';DEST=D/'load_report';DEST.mkdir(exist_ok=True)
plan=json.loads((OUT/'frozen_test_plan.json').read_text())
rows=[];byname={}
for job in plan['jobs']:
 p=OUT/(job['name']+'.json')
 if not p.exists():continue
 r=json.loads(p.read_text());m=r['metrics'];g=r['result']['global'];closed=job['args'].get('closed_loop',False)
 x=dict(name=job['name'],layout=r['layout'],gpu_mode=r['gpu_mode'],rate=job['args']['rate'],seed=job['args']['seed'],method=r['spec']['method'],closed=closed,**m)
 n=len(r['result']['requests'])
 kinds=r['result']['gpu_kind_busy_us'];hist=r['result']['gpu_batch_histogram']
 for kind in ['prep','score','exact']:
  x['gpu_'+kind+'_busy_fraction']=kinds.get(kind,0)/max(g.get('gpu_busy_us',0),1e-30)
  pairs=[(int(k.split(':')[1]),v) for k,v in hist.items() if k.startswith(kind+':')]
  x['gpu_'+kind+'_mean_batch']=sum(b*v for b,v in pairs)/max(sum(v for b,v in pairs),1)
 x['max_source_references']=g.get('max_source_references',0)
 x.update(senses_per_request=g['senses']/n,outputs_per_request=g['page_outputs']/n,unused_spec_per_request=g['globally_unused_prefetch']/n,other_use_per_request=g['owner_unused_but_other_used_prefetch']/n,raw_cache_pages=r['cache_plan']['total_cache_pages'],pin_fraction=r['spec']['pin_fraction'])
 if not closed:
  dur=m['measurement_duration_us']
  x.update(gpu_util=g.get('measurement_gpu_busy_us',0)/dur,bank_sense_util=g.get('measurement_busy_sense_us',0)/dur/256,link_util=g.get('measurement_busy_link_us',0)/dur/16,window_output_GBs=g.get('measurement_output_bytes',0)/dur/1000,unused_bank_util=g.get('measurement_globally_unused_spec_sense_us',0)/dur/256)
  measured=[q for q in r['result']['requests'] if q['phase']=='measure']
  for k in ['foreign_spec_inservice_bank_block_us','globally_unused_foreign_spec_bank_block_us','foreign_spec_inservice_link_block_us','globally_unused_foreign_spec_link_block_us']:
   x['mean_'+k]=float(np.mean([q.get(k,0) for q in measured]))
 rows.append(x);byname[job['name']]=r
fields=sorted(set().union(*(r.keys() for r in rows)))
with (DEST/'per_seed.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
groups={}
for r in rows:
 key=(r['layout'],r['gpu_mode'],r['rate'],r['method'],r['closed'])
 groups.setdefault(key,[]).append(r)
agg=[]
for key,rs in groups.items():
 a=dict(zip(['layout','gpu_mode','rate','method','closed'],key));a['seeds']=len(rs)
 for field in fields:
  vals=[r[field] for r in rs if field in r]
  if vals and all(isinstance(v,(int,float)) and not isinstance(v,bool) for v in vals):a[field]=float(np.mean(vals))
 a['states']=[r.get('stability_classification','closed_loop') for r in rs]
 agg.append(a)
(DEST/'aggregate.json').write_text(json.dumps(agg,indent=2))
lines=['# Shared-load results','',f'Completed {len(rows)} / {len(plan["jobs"])} frozen runs. Values are means across arrival seeds. Throughput measured in arrival window; all measured arrivals included in tails after drain.','']
for mode in ['dispatch_microbatch_max32','persistent_serial_lane1']:
 for layout in ['gorder','porder']:
  lines += [f'## {layout} / {mode}','','|Nominal QPS|Method|Completed QPS|Mean us|p95 us|p99 us|Pending growth|GPU %|Sense %|Link %|Sense/query|Unused spec/query|States|','|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
  for a in sorted([a for a in agg if a['gpu_mode']==mode and a['layout']==layout and not a['closed']],key=lambda x:(x['rate'],x['method'])):
   lines.append('|'+ '|'.join([str(int(a['rate'])),a['method'],f"{a['completed_qps']:.1f}",f"{a['mean_response_us']:.1f}",f"{a['p95_response_us']:.1f}",f"{a['p99_response_us']:.1f}",f"{a['pending_growth']:.1f}",f"{100*a['gpu_util']:.1f}",f"{100*a['bank_sense_util']:.1f}",f"{100*a['link_util']:.1f}",f"{a['senses_per_request']:.1f}",f"{a['unused_spec_per_request']:.1f}",','.join(a['states'])])+'|')
  lines+=['','Closed loop capacity (32 active, admission excluded from active latency):','']
  for a in agg:
   if a['gpu_mode']==mode and a['layout']==layout and a['closed']:lines.append(f"- {a['method']}: {a['completed_qps']:.1f} QPS, active p99 {a['p99_active_latency_us']:.1f} us")
  lines+=['']
(DEST/'TABLES.md').write_text('\n'.join(lines))
try:
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 for mode in ['dispatch_microbatch_max32','persistent_serial_lane1']:
  fig,axs=plt.subplots(2,3,figsize=(13,7),layout='constrained')
  for i,layout in enumerate(['gorder','porder']):
   for method,label in [('ordinary','Retuned ordinary'),('pq8t','Retuned PQ parent prediction')]:
    rr=sorted([a for a in agg if a['layout']==layout and a['gpu_mode']==mode and a['method']==method and not a['closed']],key=lambda x:x['rate'])
    for j,(metric,title,scale) in enumerate([('completed_qps','Completed QPS',1),('p95_response_us','p95 response (ms)',.001),('p99_response_us','p99 response (ms)',.001)]):
     axs[i,j].plot([r['rate']/1000 for r in rr],[r[metric]*scale for r in rr],marker='o',label=label)
     axs[i,j].set(title=layout+' — '+title,xlabel='Offered nominal kQPS');axs[i,j].grid(alpha=.25)
     if j:axs[i,j].set_yscale('log')
   axs[i,0].legend(fontsize=8)
  fig.suptitle(mode+' | shared-resource replay, measured GPU service curves')
  fig.savefig(DEST/(mode+'.png'),dpi=160);plt.close(fig)
except ImportError as e:print('plot unavailable',e)
print('summarized',len(rows),'of',len(plan['jobs']))
