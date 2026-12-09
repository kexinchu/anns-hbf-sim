from pathlib import Path
import json,statistics as st,csv,hashlib,collections,random
P=Path(__file__).resolve().parent
a=json.loads((P/'timing_full.json').read_text());g=json.loads((P/'gates_full.json').read_text())
assert len(a)==1728 and len(g)==192
qrows=[];requests=[]
for mode in ['A','Ac','B','C']:
 for qi in range(8):
  for name in ['ffma','split4','page_batch_ffma','page_batch_tc','page_flow_ffma','page_flow_tc']:
   rows=[x for x in a if x['mode']==mode and x['qi']==qi and x['kernel']==name];assert len(rows)==9
   rr=dict(mode=mode,qi=qi,kernel=name,recall=rows[0]['recall'],pages=rows[0]['pages'],scores=rows[0]['scores'],rounds=rows[0]['rounds'])
   for metric in ['device_including_reset_us','resident_us','host_response_us','final_rescore_us']:rr[metric]=st.median(x[metric] for x in rows)
   for metric in ['publish_interval_us','merge_window_us','worker_window_us','last_publish_us','first_service_publish_lag_us']:
    vals=[]
    for x in rows:
     r=x['requests']
     if metric=='publish_interval_us':v=st.mean(r[i]['publish_us']-r[i-1]['publish_us'] for i in range(1,len(r)))
     elif metric=='first_service_publish_lag_us':v=st.mean(y['first_read_us']-y['publish_us'] for y in r if y['first_read_us'] is not None)
     elif metric=='merge_window_us':v=sum(y['merge_done_us']-y['workers_done_us'] for y in r)
     elif metric=='worker_window_us':v=sum(y['workers_done_us']-y['publish_us'] for y in r)
     else:v=r[-1]['publish_us']
     vals.append(v)
    rr[metric]=st.median(vals)
   qrows.append(rr)
   for x in rows:
    for r in x['requests']:
     requests.append(dict(mode=mode,qi=qi,kernel=name,repeat=x['repeat'],**r))
summary=[]
for mode in ['A','Ac','B','C']:
 for name in ['ffma','split4','page_batch_ffma','page_batch_tc','page_flow_ffma','page_flow_tc']:
  rows=[x for x in qrows if x['mode']==mode and x['kernel']==name]
  summary.append(dict(mode=mode,kernel=name,**{k:st.mean(x[k] for x in rows) for k in rows[0] if k not in ['mode','qi','kernel']}))
for r in summary:
 ref=next(x for x in summary if x['mode']==r['mode'] and x['kernel']=='ffma')
 r['device_change_vs_ffma_pct']=100*(r['device_including_reset_us']/ref['device_including_reset_us']-1)
 r['publish_interval_change_vs_ffma_pct']=100*(r['publish_interval_us']/ref['publish_interval_us']-1)
for r in summary:
 if r['kernel']=='ffma':continue
 pairs=[(next(x for x in qrows if x['mode']==r['mode'] and x['qi']==q and x['kernel']=='ffma')['device_including_reset_us'],next(x for x in qrows if x['mode']==r['mode'] and x['qi']==q and x['kernel']==r['kernel'])['device_including_reset_us']) for q in range(8)]
 rng=random.Random(407);boot=[]
 for _ in range(4000):
  sampled=[pairs[rng.randrange(8)] for i in range(8)];boot.append(100*(sum(y for x,y in sampled)/sum(x for x,y in sampled)-1))
 boot.sort();r['paired_query_bootstrap_95_low_pct']=boot[100];r['paired_query_bootstrap_95_high_pct']=boot[3899]
for r in summary:
 r.setdefault('paired_query_bootstrap_95_low_pct',0);r.setdefault('paired_query_bootstrap_95_high_pct',0)
for name,rows in [('per_query.csv',qrows),('summary.csv',summary),('request_times.csv',requests)]:
 with (P/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(P/'analysis.json').write_text(json.dumps(dict(scope='mean of eight per-query medians; nine repeats; reset and common final rescore included',summary=summary,per_query=qrows),indent=2))
print(json.dumps(summary,indent=2))
